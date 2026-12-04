"""`POST /machines/{id}/what-if` -- score a hypothetical, store nothing.

"If torque climbed to 60 Nm, how risky would this machine be?" The scenario
goes through exactly the models and rules a real reading does, and is
returned next to the machine's current baseline, scored the same way just
now, so the two are directly comparable. Nothing is written: no reading, no
prediction, no alert.

* **Milling** -- the scenario is one full reading (the five AI4I sensors).
  The baseline is the machine's latest stored reading.
* **Turbofan** -- the RUL model reads the last 30 cycles, not one snapshot,
  so the scenario is the engine's current window with chosen sensors
  *shifted* across every cycle, in units of that sensor's training standard
  deviation (`offsets_sd`). C-MAPSS sensors are anonymous channels on very
  different scales; "+1 sd" means the same thing on every one of them.

Risk is reported the way the planner computes it (app/planner.py), so the
what-if answers "would this change what we do?", not just "would the score
move?".
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import planner
from app.config import get_settings
from app.db import get_db
from app.ml.inference_milling import score_milling_reading
from app.ml.inference_turbofan import score_turbofan_window
from app.ml.registry import ModelRegistry, get_registry
from app.models import HealthStatus, Machine, MachineType, SensorReading
from app.routers.predictions import _milling_quality_type
from app.schemas import MillingReadingIn
from app.scoring import current_run_readings

router = APIRouter(tags=["what-if"])

#: Largest shift accepted per sensor, in training standard deviations.
MAX_OFFSET_SD = 6.0


class WhatIfIn(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    #: Milling: the hypothetical reading.
    reading: MillingReadingIn | None = None
    #: Turbofan: sensor -> shift in training standard deviations, applied to
    #: every cycle of the current window.
    offsets_sd: dict[str, float] | None = Field(default=None, max_length=32)


class ScenarioScore(BaseModel):
    status: HealthStatus
    #: The model's own output (milling: raw classifier probability).
    failure_probability: float | None
    #: Planner risk: calibrated failure risk (milling) or P(failure within
    #: the planning horizon) (turbofan).
    failure_risk: float | None
    risk_basis: str
    anomaly_score: float | None
    rul_cycles: float | None
    expected_failure_cost: float | None
    recommendation: str
    explanation: dict | None
    #: The values that were scored: the reading (milling) or the last cycle
    #: of the window, after any shift (turbofan).
    inputs: dict


class AdjustableSensor(BaseModel):
    name: str
    #: One training standard deviation, in the sensor's own units.
    sd: float
    #: Current value (last cycle of the window).
    value: float


class WhatIfOut(BaseModel):
    machine_id: int
    machine_type: MachineType
    baseline: ScenarioScore | None
    scenario: ScenarioScore
    #: Turbofan only: the sensors `offsets_sd` may shift.
    adjustable: list[AdjustableSensor] = []
    max_offset_sd: float = MAX_OFFSET_SD


def _score(result: dict, inputs: dict, risk: float | None, basis: str) -> ScenarioScore:
    settings = get_settings()
    costs = planner.Costs(settings.cost_unplanned_failure, settings.cost_planned_maintenance)
    return ScenarioScore(
        status=HealthStatus(result["status"]),
        failure_probability=result.get("failure_probability"),
        failure_risk=risk,
        risk_basis=basis,
        anomaly_score=result.get("anomaly_score"),
        rul_cycles=result.get("rul_cycles"),
        expected_failure_cost=risk * costs.unplanned_failure if risk is not None else None,
        recommendation=planner.recommendation(risk, costs),
        explanation=result.get("explanation"),
        inputs=inputs,
    )


def _milling(db: Session, machine: Machine, body: WhatIfIn, registry: ModelRegistry) -> WhatIfOut:
    if body.reading is None:
        raise HTTPException(422, "a milling what-if needs `reading`")
    if body.offsets_sd is not None:
        raise HTTPException(422, "`offsets_sd` applies to turbofan engines only")
    calibration = registry.failure_classifier.calibration

    def score(payload: dict) -> ScenarioScore:
        result = score_milling_reading(payload, registry)
        risk = planner.milling_failure_probability([result["failure_probability"]], calibration)
        return _score(result, payload, risk, "failure_risk_this_reading")

    scenario = body.reading.model_dump()
    scenario["type"] = _milling_quality_type(machine, body.reading.type)
    latest = db.scalar(
        select(SensorReading.payload)
        .where(SensorReading.machine_id == machine.id)
        .order_by(SensorReading.id.desc())
        .limit(1)
    )
    return WhatIfOut(
        machine_id=machine.id,
        machine_type=machine.machine_type,
        baseline=score(dict(latest)) if latest else None,
        scenario=score(scenario),
    )


def _turbofan(db: Session, machine: Machine, body: WhatIfIn, registry: ModelRegistry) -> WhatIfOut:
    if body.reading is not None:
        raise HTTPException(422, "`reading` applies to milling machines only")
    bundle = registry.rul_model
    sensors = [f for f in bundle.features if f.startswith("sensor_")]
    sd = {f: float(s) for f, s in zip(bundle.features, bundle.scaler.scale_, strict=True)}
    offsets = body.offsets_sd or {}
    unknown = sorted(set(offsets) - set(sensors))
    if unknown:
        raise HTTPException(422, f"not adjustable: {unknown}; adjustable sensors: {sensors}")
    too_far = sorted(k for k, v in offsets.items() if abs(v) > MAX_OFFSET_SD)
    if too_far:
        raise HTTPException(422, f"offsets beyond ±{MAX_OFFSET_SD} sd: {too_far}")

    window = [r.payload for r in current_run_readings(db, machine.id, bundle.window)]
    if len(window) < bundle.window:
        raise HTTPException(
            409,
            f"engine has {len(window)} of the {bundle.window} cycles the model needs; "
            "try again once it has more history",
        )
    shifted = [
        {**r, **{k: r[k] + v * sd[k] for k, v in offsets.items()}} for r in window
    ]
    horizon = get_settings().planning_horizon_cycles

    def score(rows: list[dict]) -> ScenarioScore:
        result = score_turbofan_window(rows, bundle)
        risk = planner.turbofan_failure_probability(
            result.get("rul_cycles"), result.get("explanation"), horizon
        )
        inputs = {k: rows[-1][k] for k in sensors}
        return _score(result, inputs, risk, f"failure_within_{horizon}_cycles")

    return WhatIfOut(
        machine_id=machine.id,
        machine_type=machine.machine_type,
        baseline=score(window),
        scenario=score(shifted),
        adjustable=[AdjustableSensor(name=s, sd=sd[s], value=window[-1][s]) for s in sensors],
    )


@router.post("/machines/{machine_id}/what-if", response_model=WhatIfOut)
def what_if(
    machine_id: int,
    body: WhatIfIn,
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_registry),
) -> WhatIfOut:
    machine = db.get(Machine, machine_id)
    if machine is None:
        raise HTTPException(404, f"machine {machine_id} not found")
    if machine.machine_type == MachineType.MILLING:
        return _milling(db, machine, body, registry)
    return _turbofan(db, machine, body, registry)
