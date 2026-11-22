"""Live sensor + prediction stream -- section 18 of the PRD.

One simulator state per machine, ticked every `settings.simulator_interval_seconds`
by a single background task started at app startup. Every connected WebSocket
client receives every tick as JSON: `{machine_id, reading, prediction}`. One
broadcast loop fanned out to whoever is connected, not per-client polling --
Redis pub/sub is the natural next step if this ever needs to run behind more
than one backend process, but for one process an in-memory fan-out is enough.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from app.config import get_settings
from app.db import SessionLocal
from app.ml.registry import get_registry
from app.models import Machine, MachineType
from app.scoring import score_and_store
from app.simulator import MillingSimState, TurbofanSimState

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


def _get_sim_state(machine: Machine):
    if machine.id not in _sim_states:
        if machine.machine_type == MachineType.MILLING:
            _sim_states[machine.id] = MillingSimState(
                quality_type=machine.quality_type or "M", seed=machine.id
            )
        else:
            # Cycle through the 100 real FD001 test engines by machine id, so
            # distinct turbofan machines replay distinct real trajectories.
            unit = ((machine.id - 1) % 100) + 1
            _sim_states[machine.id] = TurbofanSimState(unit=unit)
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


def _tick_message(machine: Machine, payload: dict, prediction) -> dict:
    return {
        "machine_id": machine.id,
        "machine_name": machine.name,
        "machine_type": machine.machine_type.value,
        "reading": payload,
        "prediction": {
            "failure_probability": prediction.failure_probability,
            "anomaly_score": prediction.anomaly_score,
            "rul_cycles": prediction.rul_cycles,
            "status": prediction.status.value,
            "ts": prediction.ts.isoformat(),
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
                state = _get_sim_state(machine)
                payload, cycle = _reading_to_payload(machine, state.tick())
                prediction = score_and_store(db, machine, payload, cycle, registry)
            except Exception:
                db.rollback()
                logger.exception("simulator: failed to tick machine %s", machine.id)
                continue
            messages.append(_tick_message(machine, payload, prediction))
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
    return len(messages)


async def simulator_loop() -> None:
    """Background task for the app's lifetime.

    Nothing inside the loop body is allowed to end the task: before, a single
    uncaught exception (a missing data file, a DB hiccup, a race in
    `broadcast`) killed it silently and the dashboard stopped updating until
    the process was restarted. Only cancellation (app shutdown) stops it.
    """
    registry = get_registry()
    while True:
        await asyncio.sleep(settings.simulator_interval_seconds)
        if not manager.has_connections:
            continue  # nothing to score for; nobody is watching
        try:
            await run_simulator_tick(registry)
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
