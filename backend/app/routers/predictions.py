"""Score a reading: validate it, then hand off to the shared scoring path.

Dispatches on `machine.machine_type` -- milling machines are scored from the
single reading just submitted; turbofan engines are scored from their last
`window` stored readings, since the RUL model needs a sequence. The actual
store-and-score work is shared with the WebSocket simulator loop via
`app.scoring.score_and_store`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.alerts import event_message
from app.db import get_db
from app.ml.registry import ModelRegistry, get_registry
from app.models import Machine, MachineType, Prediction
from app.schemas import MillingReadingIn, PredictionOut, TurbofanReadingIn
from app.scoring import score_and_store
from app.security import require_api_key
from app.ws import broadcast_from_thread

router = APIRouter(tags=["predictions"])


def _flatten_turbofan(reading: TurbofanReadingIn) -> dict:
    """`{op_setting_1, op_setting_2, op_setting_3, sensors: {...}}` -> one flat dict.

    This is the storage/inference contract every turbofan reading follows --
    see `inference_turbofan`'s docstring.
    """
    return {
        "op_setting_1": reading.op_setting_1,
        "op_setting_2": reading.op_setting_2,
        "op_setting_3": reading.op_setting_3,
        **reading.sensors,
    }


def _milling_quality_type(machine: Machine, reading_type: str | None) -> str:
    """The quality tier to score with: the machine's own, which a reading may not contradict."""
    if reading_type is None:
        if machine.quality_type is None:
            raise HTTPException(422, "reading has no `type` and the machine has no quality_type")
        return machine.quality_type
    if machine.quality_type is not None and reading_type != machine.quality_type:
        raise HTTPException(
            422,
            f"reading type {reading_type!r} contradicts machine quality_type "
            f"{machine.quality_type!r}",
        )
    return reading_type


@router.post(
    "/machines/{machine_id}/score",
    response_model=PredictionOut,
    status_code=201,
    dependencies=[Depends(require_api_key)],
)
def score_reading(
    machine_id: int,
    body: dict,
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_registry),
) -> Prediction:
    machine = db.get(Machine, machine_id)
    if machine is None:
        raise HTTPException(404, f"machine {machine_id} not found")

    try:
        if machine.machine_type == MachineType.MILLING:
            parsed = MillingReadingIn.model_validate(body)
            payload = parsed.model_dump()
            cycle = None
            payload["type"] = _milling_quality_type(machine, parsed.type)
        else:
            parsed = TurbofanReadingIn.model_validate(body)
            payload = _flatten_turbofan(parsed)
            cycle = parsed.cycle
    except ValidationError as exc:
        # Without input/ctx: the rejected input may be NaN and the ctx may hold
        # an exception object, neither of which can be serialised to JSON --
        # the 422 would otherwise turn into a 500.
        raise HTTPException(
            422, exc.errors(include_url=False, include_context=False, include_input=False)
        ) from exc

    prediction, alert_events = score_and_store(db, machine, payload, cycle, registry)
    broadcast_from_thread([event_message(e) for e in alert_events])
    return prediction
