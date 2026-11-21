"""Machine list and detail endpoints -- the fleet dashboard's main data source."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from app.db import get_db
from app.models import Machine, Prediction, SensorReading
from app.schemas import MachineCreate, MachineOut, MachineSummary, PredictionOut, ReadingOut

from app.security import require_api_key

router = APIRouter(prefix="/machines", tags=["machines"])

#: History endpoints return at most this many rows per request.
MAX_LIMIT = 1000
Limit = Query(100, ge=1, le=MAX_LIMIT, description=f"rows to return, 1-{MAX_LIMIT}")


@router.get("", response_model=list[MachineSummary])
def list_machines(db: Session = Depends(get_db)) -> list[MachineSummary]:
    """Every machine, with its latest known status -- backs the fleet dashboard tiles.

    One query for the whole fleet: each machine outer-joined to its newest
    prediction (highest id, which is insertion order). It used to run one
    extra query per machine.
    """
    latest_ids = (
        select(func.max(Prediction.id).label("id"))
        .group_by(Prediction.machine_id)
        .subquery()
    )
    latest = aliased(Prediction, select(Prediction).join(
        latest_ids, Prediction.id == latest_ids.c.id
    ).subquery())
    rows = db.execute(
        select(Machine, latest)
        .outerjoin(latest, latest.machine_id == Machine.id)
        .order_by(Machine.id)
    ).all()
    return [
        MachineSummary(
            **MachineOut.model_validate(m).model_dump(),
            latest_status=p.status if p else None,
            latest_failure_probability=p.failure_probability if p else None,
            latest_anomaly_score=p.anomaly_score if p else None,
            latest_rul_cycles=p.rul_cycles if p else None,
            latest_prediction_ts=p.ts if p else None,
        )
        for m, p in rows
    ]


@router.post(
    "", response_model=MachineOut, status_code=201, dependencies=[Depends(require_api_key)]
)
def create_machine(payload: MachineCreate, db: Session = Depends(get_db)) -> Machine:
    machine = Machine(**payload.model_dump())
    db.add(machine)
    db.commit()
    db.refresh(machine)
    return machine


def _get_or_404(db: Session, machine_id: int) -> Machine:
    machine = db.get(Machine, machine_id)
    if machine is None:
        raise HTTPException(404, f"machine {machine_id} not found")
    return machine


@router.get("/{machine_id}", response_model=MachineOut)
def get_machine(machine_id: int, db: Session = Depends(get_db)) -> Machine:
    return _get_or_404(db, machine_id)


@router.get("/{machine_id}/readings", response_model=list[ReadingOut])
def get_machine_readings(
    machine_id: int, limit: int = Limit, db: Session = Depends(get_db)
) -> list[ReadingOut]:
    """Most recent readings, oldest-first -- what the detail page's sensor charts plot."""
    _get_or_404(db, machine_id)

    rows = db.scalars(
        select(SensorReading)
        .where(SensorReading.machine_id == machine_id)
        .order_by(SensorReading.id.desc())
        .limit(limit)
    ).all()
    return list(reversed(rows))


@router.get("/{machine_id}/predictions", response_model=list[PredictionOut])
def get_machine_predictions(
    machine_id: int, limit: int = Limit, db: Session = Depends(get_db)
) -> list[PredictionOut]:
    _get_or_404(db, machine_id)
    rows = db.scalars(
        select(Prediction)
        .where(Prediction.machine_id == machine_id)
        .order_by(Prediction.id.desc())
        .limit(limit)
    ).all()
    return list(reversed(rows))
