"""Alert list, history and acknowledgement endpoints.

`GET /alerts` serves both the dashboard ("what is open right now") and the
alert history page (everything, filtered and paged). The total number of
matching alerts is returned in the `X-Total-Count` header so the history page
can page without a second request.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.alerts import AlertEvent, event_message
from app.db import get_db
from app.models import Alert, AlertKind, AlertSeverity, utcnow
from app.schemas import AlertOut
from app.ws import broadcast_from_thread

router = APIRouter(prefix="/alerts", tags=["alerts"])

MAX_LIMIT = 1000

#: `open` = active or acknowledged: everything not yet resolved.
AlertStateFilter = Literal["active", "acknowledged", "open", "resolved"]


@router.get("", response_model=list[AlertOut])
def list_alerts(
    response: Response,
    state: AlertStateFilter | None = None,
    severity: AlertSeverity | None = None,
    kind: AlertKind | None = None,
    machine_id: int | None = None,
    unacknowledged_only: bool = False,
    limit: int = Query(200, ge=1, le=MAX_LIMIT),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[Alert]:
    conditions = []
    if state in ("active", "acknowledged", "open"):
        conditions.append(Alert.resolved_at.is_(None))
    if state == "active":
        conditions.append(Alert.acknowledged.is_(False))
    elif state == "acknowledged":
        conditions.append(Alert.acknowledged.is_(True))
    elif state == "resolved":
        conditions.append(Alert.resolved_at.is_not(None))
    if unacknowledged_only:
        conditions.append(Alert.acknowledged.is_(False))
    if severity is not None:
        conditions.append(Alert.severity == severity)
    if kind is not None:
        conditions.append(Alert.kind == kind)
    if machine_id is not None:
        conditions.append(Alert.machine_id == machine_id)

    total = db.scalar(select(func.count()).select_from(Alert).where(*conditions))
    response.headers["X-Total-Count"] = str(total)

    # joinedload: machine_name comes along in the same query, not one per alert.
    stmt = (
        select(Alert)
        .options(joinedload(Alert.machine))
        .where(*conditions)
        .order_by(Alert.ts.desc(), Alert.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())


@router.post("/{alert_id}/acknowledge", response_model=AlertOut)
def acknowledge_alert(alert_id: int, db: Session = Depends(get_db)) -> Alert:
    """Record that someone is on it. Idempotent; the alert stays open until it clears."""
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(404, f"alert {alert_id} not found")
    if not alert.acknowledged:
        alert.acknowledged = True
        alert.acknowledged_at = utcnow()
        db.commit()
        db.refresh(alert)
        # Other open dashboards drop it from their "needs attention" list too.
        broadcast_from_thread([event_message(AlertEvent("acknowledged", alert))])
    return alert
