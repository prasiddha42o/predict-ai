"""Live sensor + prediction stream -- section 18 of the PRD.

One simulator state per machine, ticked every `settings.simulator_interval_seconds`
by a single background task started at app startup. Every connected WebSocket
client receives every message as JSON, tagged by `type`:

* `{"type": "tick", machine_id, reading, prediction, ...}` -- every reading;
* `{"type": "alert", "event", "alert"}` -- an alert raised, escalated,
  resolved or acknowledged, so dashboards show it the moment it happens
  instead of on their next poll.

One
broadcast loop fanned out to whoever is connected, not per-client polling --
Redis pub/sub is the natural next step if this ever needs to run behind more
than one backend process, but for one process an in-memory fan-out is enough.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from datetime import datetime, timedelta, timezone
from typing import Any

import anyio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.alerts import event_message
from app.config import get_settings
from app.db import SessionLocal
from app.ml.registry import get_registry
from app.models import Machine, MachineType, Prediction, SensorReading, utcnow
from app.scoring import score_and_store
from app.simulator import MillingSimState, TurbofanSimState, life_cycles, replay_units

router = APIRouter()
settings = get_settings()
logger = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    @property
    def has_connections(self) -> bool:
        return bool(self._connections)

    async def broadcast(self, message: dict) -> None:
        text = json.dumps(message, default=str)
        dead = []
        # Iterate over a snapshot: `send_text` yields to the event loop, and a
        # client connecting or disconnecting during that await mutates the
        # set -- iterating the live set raises "Set changed size during
        # iteration", which used to kill the whole simulator task.
        for ws in list(self._connections):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()
_sim_states: dict[int, Any] = {}

#: When the simulator last completed a tick (UTC), for the readiness probe.
last_tick_at: datetime | None = None


def _turbofan_start_cycle(machine: Machine, db: Session | None, life_cycles: int) -> int:
    """Where a turbofan replay should (re)start.

    Resumes after the last cycle already stored for this machine, so a server
    restart continues the engine's run instead of jumping back to cycle 1
    (which would start a new run and throw away its 30-cycle window). A
    brand-new engine starts at a staggered point in its first 60% of life, so
    a freshly seeded fleet isn't six identical engines all at cycle 1.
    """
    if db is not None:
        last_cycle = db.scalar(
            select(SensorReading.cycle)
            .where(SensorReading.machine_id == machine.id)
            .order_by(SensorReading.id.desc())
            .limit(1)
        )
        if last_cycle is not None:
            return int(last_cycle)
    return random.Random(machine.id).randint(0, int(life_cycles * 0.6))


def _get_sim_state(machine: Machine, db: Session | None = None):
    if machine.id not in _sim_states:
        if machine.machine_type == MachineType.MILLING:
            _sim_states[machine.id] = MillingSimState(
                quality_type=machine.quality_type or "M", seed=machine.id
            )
        else:
            # Distinct engines replay distinct held-out run-to-failure units.
            units = replay_units()
            unit = units[(machine.id - 1) % len(units)]
            start = _turbofan_start_cycle(machine, db, life_cycles(unit))
            _sim_states[machine.id] = TurbofanSimState(unit=unit, start_cycle=start)
    return _sim_states[machine.id]


def _reading_to_payload(machine: Machine, reading: dict) -> tuple[dict, int | None]:
    if machine.machine_type == MachineType.MILLING:
        return reading, None
    cycle = reading["cycle"]
    payload = {
        "op_setting_1": reading["op_setting_1"],
        "op_setting_2": reading["op_setting_2"],
        "op_setting_3": reading["op_setting_3"],
        **reading["sensors"],
    }
    return payload, cycle


def _tick_message(machine: Machine, payload: dict, cycle: int | None, prediction) -> dict:
    return {
        "type": "tick",
        "machine_id": machine.id,
        "machine_name": machine.name,
        "machine_type": machine.machine_type.value,
        "reading": payload,
        "cycle": cycle,  # engine cycle for turbofans, None for milling
        "prediction": {
            "id": prediction.id,
            "failure_probability": prediction.failure_probability,
            "anomaly_score": prediction.anomaly_score,
            "rul_cycles": prediction.rul_cycles,
            "status": prediction.status.value,
            "ts": prediction.ts.isoformat(),
            # Same explanation the REST endpoint returns: without it the
            # detail page's "top contributing signals" panel vanished on the
            # first live tick.
            "explanation": prediction.explanation,
        },
    }


def _tick_all_machines(registry) -> list[dict]:
    """Tick, score and store every machine once; return the messages to send.

    Synchronous on purpose: database access and model inference are blocking
    calls, so `run_simulator_tick` runs this on a worker thread. Done inline
    in the async loop, a fleet tick (~24 readings x ~10 ms) froze the event
    loop -- and with it every WebSocket and every async request -- each time.

    Each machine is isolated: an exception while simulating or scoring one
    machine is logged, its transaction rolled back, and the loop moves on to
    the next machine -- one bad machine must not freeze the whole fleet.
    """
    db = SessionLocal()
    messages: list[dict] = []
    try:
        machines = db.scalars(select(Machine).order_by(Machine.id)).all()
        for machine in machines:
            try:
                state = _get_sim_state(machine, db)
                payload, cycle = _reading_to_payload(machine, state.tick())
                prediction, alert_events = score_and_store(db, machine, payload, cycle, registry)
                tick = _tick_message(machine, payload, cycle, prediction)
                alerts = [event_message(e) for e in alert_events]
            except Exception:
                db.rollback()
                logger.exception("simulator: failed to tick machine %s", machine.id)
                continue
            messages.append(tick)
            messages.extend(alerts)
    finally:
        db.close()
    return messages


async def run_simulator_tick(registry) -> int:
    """One fleet tick: score off the event loop, then broadcast. Returns machines ticked."""
    messages = await asyncio.to_thread(_tick_all_machines, registry)
    for message in messages:
        await manager.broadcast(message)
    global last_tick_at
    last_tick_at = datetime.now(timezone.utc)
    return sum(1 for m in messages if m["type"] == "tick")


def broadcast_from_thread(messages: list[dict]) -> None:
    """Broadcast from a sync endpoint (running in a worker thread).

    Best effort: the write it reports on has already been committed, so a
    failed push must not turn a successful request into an error -- the
    dashboard's periodic resync will catch it up.
    """
    if not messages or not manager.has_connections:
        return
    try:
        for message in messages:
            anyio.from_thread.run(manager.broadcast, message)
    except Exception:
        logger.exception("could not push %d live message(s)", len(messages))


#: Prune old history every this many ticks (~5 min at the default 3 s).
_PRUNE_EVERY_TICKS = 100


def prune_history(retention_hours: float) -> tuple[int, int]:
    """Delete readings and predictions older than the retention window.

    With the simulator running continuously, every machine writes a reading
    and a prediction every few seconds -- ~57k rows/hour for the demo fleet.
    Alerts and maintenance records are kept: they're the long-term record.
    Returns (predictions deleted, readings deleted).
    """
    cutoff = utcnow() - timedelta(hours=retention_hours)
    db = SessionLocal()
    try:
        preds = db.execute(delete(Prediction).where(Prediction.ts < cutoff)).rowcount
        still_referenced = select(Prediction.reading_id).where(Prediction.reading_id.is_not(None))
        reads = db.execute(
            delete(SensorReading).where(
                SensorReading.ts < cutoff, SensorReading.id.not_in(still_referenced)
            )
        ).rowcount
        db.commit()
        return preds, reads
    finally:
        db.close()


async def simulator_loop() -> None:
    """Background task for the app's lifetime.

    Nothing inside the loop body is allowed to end the task: before, a single
    uncaught exception (a missing data file, a DB hiccup, a race in
    `broadcast`) killed it silently and the dashboard stopped updating until
    the process was restarted. Only cancellation (app shutdown) stops it.
    """
    registry = get_registry()
    ticks = 0
    while True:
        await asyncio.sleep(settings.simulator_interval_seconds)
        # Monitoring that only happens while someone has the dashboard open
        # isn't monitoring: by default the fleet is scored (and alerts raised)
        # whether or not a browser is connected.
        if not settings.simulator_run_without_clients and not manager.has_connections:
            continue
        try:
            await run_simulator_tick(registry)
            ticks += 1
            if ticks % _PRUNE_EVERY_TICKS == 0:
                await asyncio.to_thread(prune_history, settings.history_retention_hours)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("simulator: tick failed; retrying next interval")


@router.websocket("/ws/live")
async def live_feed(websocket: WebSocket) -> None:
    """Connect, then just listen -- the server pushes every tick, the client sends nothing."""
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(websocket)
