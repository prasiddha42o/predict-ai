"""Score-and-store, shared by the REST prediction endpoint and the WebSocket
simulator loop so the two paths can't diverge on what "scoring a reading"
means.
"""

from __future__ import annotations

from typing import NamedTuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.alerts import AlertEvent, evaluate_alerts
from app.ml.inference_milling import score_milling_reading
from app.ml.inference_turbofan import score_turbofan_window
from app.ml.registry import ModelRegistry
from app.models import HealthStatus, Machine, MachineType, Prediction, SensorReading, utcnow


class ScoredReading(NamedTuple):
    prediction: Prediction
    #: Alerts raised, escalated or resolved by this reading.
    alert_events: list[AlertEvent]


def current_run_readings(db: Session, machine_id: int, window: int) -> list[SensorReading]:
    """The newest readings of a turbofan engine's *current run*, oldest first.

    At most `window` rows are read -- never the machine's whole history, which
    grows without bound. Within one run an engine's cycle counter only
    increases; a cycle that is not greater than the one before it means a new
    run started (the simulator looped back to cycle 1, the process restarted
    and replayed from the beginning, or the engine was overhauled). Readings
    from the previous run must not leak into the window, so the result is cut
    at the last such reset.

    Ordered by insertion (`id`), not by `cycle`: sorting by cycle interleaves
    runs (two "cycle 186" rows from different runs sit next to each other) and
    froze the prediction on the end of the first run forever.
    """
    rows = db.scalars(
        select(SensorReading)
        .where(SensorReading.machine_id == machine_id)
        .order_by(SensorReading.id.desc())
        .limit(window)
    ).all()
    rows = list(reversed(rows))
    start = 0
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1].cycle, rows[i].cycle
        if prev is None or cur is None or cur <= prev:
            start = i
    return rows[start:]


def score_and_store(
    db: Session,
    machine: Machine,
    payload: dict,
    cycle: int | None,
    registry: ModelRegistry,
) -> ScoredReading:
    """Store one reading, score it, update the machine's alerts, commit."""
    reading = SensorReading(machine_id=machine.id, cycle=cycle, payload=payload)
    db.add(reading)
    db.flush()  # assigns reading.id without committing yet

    if machine.machine_type == MachineType.MILLING:
        result = score_milling_reading(payload, registry)
    else:
        bundle = registry.rul_model
        history = current_run_readings(db, machine.id, bundle.window)
        result = score_turbofan_window([r.payload for r in history], bundle)

    prediction = Prediction(
        machine_id=machine.id,
        reading_id=reading.id,
        ts=utcnow(),
        failure_probability=result.get("failure_probability"),
        anomaly_score=result.get("anomaly_score"),
        rul_cycles=result.get("rul_cycles"),
        status=HealthStatus(result["status"]),
        explanation=result.get("explanation"),
    )
    db.add(prediction)
    db.flush()
    events = evaluate_alerts(db, machine, prediction)
    db.commit()
    db.refresh(prediction)
    return ScoredReading(prediction, events)
