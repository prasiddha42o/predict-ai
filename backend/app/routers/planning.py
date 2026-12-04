"""`GET /planner` -- the fleet ranked by expected cost of leaving each machine running."""

from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import planner
from app.config import get_settings
from app.db import get_db
from app.ml.registry import ModelRegistry, get_registry
from app.models import Alert, HealthStatus, Machine, MachineType, MaintenanceRecord, Prediction

router = APIRouter(prefix="/planner", tags=["planner"])


class PlanRow(BaseModel):
    machine_id: int
    machine_name: str
    machine_type: MachineType
    status: HealthStatus | None
    #: What `failure_probability` means for this row: calibrated failure risk
    #: of recent readings (milling) or P(failure within the horizon) (turbofan).
    risk_basis: str
    failure_probability: float | None
    rul_cycles: float | None
    expected_failure_cost: float | None
    #: Expected failure cost minus the cost of a planned visit. Positive =
    #: servicing now is expected to save this much.
    net_saving_if_serviced: float | None
    recommendation: str
    open_alerts: int
    last_maintenance_date: date | None
    latest_prediction_ts: datetime | None


class Plan(BaseModel):
    cost_unplanned_failure: float
    cost_planned_maintenance: float
    horizon_cycles: int
    break_even_probability: float
    #: False if models/failure_classifier/calibration.json is missing and raw
    #: milling probabilities were used.
    calibrated: bool
    expected_failure_cost_total: float
    machines_to_service: int
    expected_saving_if_serviced: float
    rows: list[PlanRow]


def _recent_predictions(db: Session, n: int) -> dict[int, list]:
    """Each machine's last `n` predictions, oldest first. One query."""
    rn = (
        func.row_number()
        .over(partition_by=Prediction.machine_id, order_by=Prediction.id.desc())
        .label("rn")
    )
    recent = select(Prediction.id, rn).subquery()
    rows = db.scalars(
        select(Prediction)
        .join(recent, recent.c.id == Prediction.id)
        .where(recent.c.rn <= n)
        .order_by(Prediction.machine_id, Prediction.id)
    ).all()
    by_machine: dict[int, list] = {}
    for p in rows:
        by_machine.setdefault(p.machine_id, []).append(p)
    return by_machine


@router.get("", response_model=Plan)
def get_plan(
    failure_cost: float | None = Query(None, gt=0, description="cost of an unplanned failure"),
    maintenance_cost: float | None = Query(None, gt=0, description="cost of a planned visit"),
    horizon_cycles: int | None = Query(None, ge=1, le=125, description="turbofan horizon"),
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_registry),
) -> Plan:
    settings = get_settings()
    costs = planner.Costs(
        unplanned_failure=failure_cost or settings.cost_unplanned_failure,
        planned_maintenance=maintenance_cost or settings.cost_planned_maintenance,
    )
    horizon = horizon_cycles or settings.planning_horizon_cycles
    calibration = registry.failure_classifier.calibration

    machines = db.scalars(select(Machine).order_by(Machine.id)).all()
    recent = _recent_predictions(db, planner.MILLING_SMOOTHING_READINGS)
    open_alerts = dict(
        db.execute(
            select(Alert.machine_id, func.count())
            .where(Alert.resolved_at.is_(None))
            .group_by(Alert.machine_id)
        ).all()
    )
    last_maintenance = dict(
        db.execute(
            select(MaintenanceRecord.machine_id, func.max(MaintenanceRecord.maintenance_date))
            .group_by(MaintenanceRecord.machine_id)
        ).all()
    )

    rows: list[PlanRow] = []
    for m in machines:
        preds = recent.get(m.id, [])
        latest = preds[-1] if preds else None
        if m.machine_type == MachineType.MILLING:
            basis = "failure_risk_recent_readings"
            prob = planner.milling_failure_probability(
                [p.failure_probability for p in preds], calibration
            )
        else:
            basis = f"failure_within_{horizon}_cycles"
            prob = (
                planner.turbofan_failure_probability(
                    latest.rul_cycles, latest.explanation, horizon
                )
                if latest
                else None
            )
        expected = prob * costs.unplanned_failure if prob is not None else None
        rows.append(
            PlanRow(
                machine_id=m.id,
                machine_name=m.name,
                machine_type=m.machine_type,
                status=latest.status if latest else None,
                risk_basis=basis,
                failure_probability=prob,
                rul_cycles=latest.rul_cycles if latest else None,
                expected_failure_cost=expected,
                net_saving_if_serviced=(
                    expected - costs.planned_maintenance if expected is not None else None
                ),
                recommendation=planner.recommendation(prob, costs),
                open_alerts=open_alerts.get(m.id, 0),
                last_maintenance_date=last_maintenance.get(m.id),
                latest_prediction_ts=latest.ts if latest else None,
            )
        )

    # Highest expected cost first; machines with no estimate last.
    rows.sort(key=lambda r: (r.expected_failure_cost is None, -(r.expected_failure_cost or 0)))
    to_service = [r for r in rows if r.recommendation == "service_now"]
    return Plan(
        cost_unplanned_failure=costs.unplanned_failure,
        cost_planned_maintenance=costs.planned_maintenance,
        horizon_cycles=horizon,
        break_even_probability=costs.break_even_probability,
        calibrated=calibration is not None,
        expected_failure_cost_total=sum(r.expected_failure_cost or 0 for r in rows),
        machines_to_service=len(to_service),
        expected_saving_if_serviced=sum(r.net_saving_if_serviced or 0 for r in to_service),
        rows=rows,
    )
