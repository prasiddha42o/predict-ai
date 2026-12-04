"""`GET /analytics` -- what happened to alerts, and what maintenance cost.

Alert outcomes: how many alerts of each kind were raised, how many are still
open, how long they took to be acknowledged and to clear, and how many
cleared before anyone acknowledged them -- a high share there means alerts
nobody needed to act on, i.e. noise worth tuning out.

Maintenance: cost per month and per machine, and how much of it followed an
alert on the same machine within `ALERT_LEAD_DAYS` -- a first, label-light
check of whether alerts point at work that actually gets done.

Computed in Python over the window's rows rather than in SQL: the same code
runs on SQLite and PostgreSQL, and alert/maintenance volumes are small (they
are kept, not pruned, but grow per episode, not per reading).
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.db import get_db
from app.models import Alert, AlertKind, AlertSeverity, MaintenanceRecord, utcnow

router = APIRouter(prefix="/analytics", tags=["analytics"])

#: Maintenance within this many days after an alert on the same machine
#: counts as following that alert.
ALERT_LEAD_DAYS = 7
#: Upper bound on rows read per table, whatever the window.
MAX_ROWS = 50_000


class KindOutcome(BaseModel):
    kind: AlertKind
    raised: int
    active: int
    acknowledged: int
    resolved: int
    #: Of the resolved ones: cleared before anyone acknowledged them.
    resolved_unacknowledged: int
    median_minutes_to_acknowledge: float | None
    median_minutes_to_resolve: float | None


class DailyAlerts(BaseModel):
    day: date
    warning: int
    critical: int


class MachineCount(BaseModel):
    machine_id: int
    machine_name: str
    value: float


class MonthlyCost(BaseModel):
    month: str  # YYYY-MM
    milling: float
    turbofan: float
    records: int


class AlertAnalytics(BaseModel):
    total: int
    open: int
    by_kind: list[KindOutcome]
    daily: list[DailyAlerts]
    top_machines: list[MachineCount]


class MaintenanceAnalytics(BaseModel):
    records: int
    total_cost: float
    median_cost: float | None
    monthly: list[MonthlyCost]
    top_machines_by_cost: list[MachineCount]
    #: Share of maintenance records preceded by an alert on the same machine
    #: within ALERT_LEAD_DAYS. None without any records.
    followed_alert_share: float | None
    alert_lead_days: int


class Analytics(BaseModel):
    days: int
    since: datetime
    alerts: AlertAnalytics
    maintenance: MaintenanceAnalytics


def _median_minutes(deltas: list[timedelta]) -> float | None:
    return round(statistics.median(d.total_seconds() for d in deltas) / 60, 1) if deltas else None


def _top(counter: Counter, names: dict[int, str], n: int = 5) -> list[MachineCount]:
    return [
        MachineCount(machine_id=mid, machine_name=names[mid], value=round(v, 2))
        for mid, v in counter.most_common(n)
    ]


def _alert_analytics(alerts: list[Alert], since: datetime) -> AlertAnalytics:
    by_kind = []
    for kind in AlertKind:
        rows = [a for a in alerts if a.kind == kind]
        resolved = [a for a in rows if a.resolved_at is not None]
        by_kind.append(
            KindOutcome(
                kind=kind,
                raised=len(rows),
                active=sum(a.state == "active" for a in rows),
                acknowledged=sum(a.state == "acknowledged" for a in rows),
                resolved=len(resolved),
                resolved_unacknowledged=sum(a.acknowledged_at is None for a in resolved),
                median_minutes_to_acknowledge=_median_minutes(
                    [a.acknowledged_at - a.ts for a in rows
                     if a.acknowledged_at is not None and a.acknowledged_at >= a.ts]
                ),
                # `ts` moves forward when an alert escalates, so this is time
                # from the alert's current severity to clearing.
                median_minutes_to_resolve=_median_minutes(
                    [a.resolved_at - a.ts for a in resolved if a.resolved_at >= a.ts]
                ),
            )
        )

    per_day: dict[date, Counter] = defaultdict(Counter)
    for a in alerts:
        per_day[a.ts.date()][a.severity] += 1
    n_days = (utcnow().date() - since.date()).days + 1
    days = [since.date() + timedelta(days=i) for i in range(n_days)]
    daily = [
        DailyAlerts(
            day=d,
            warning=per_day[d][AlertSeverity.WARNING],
            critical=per_day[d][AlertSeverity.CRITICAL],
        )
        for d in days
    ]
    names = {a.machine_id: a.machine.name for a in alerts}
    return AlertAnalytics(
        total=len(alerts),
        open=sum(a.resolved_at is None for a in alerts),
        by_kind=by_kind,
        daily=daily,
        top_machines=_top(Counter(a.machine_id for a in alerts), names),
    )


def _months(start: date, end: date) -> list[str]:
    """Every YYYY-MM from start's month to end's month, inclusive."""
    months, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def _maintenance_analytics(
    records: list[MaintenanceRecord], alert_days: dict[int, list[date]], since: date
) -> MaintenanceAnalytics:
    # Every month in the window, zeros included: a month with no maintenance
    # is a data point, not a gap to close up on the time axis.
    monthly: dict[str, dict] = {
        key: {"milling": 0.0, "turbofan": 0.0, "records": 0}
        for key in _months(since, utcnow().date())
    }
    for r in records:
        key = r.maintenance_date.strftime("%Y-%m")
        row = monthly.setdefault(key, {"milling": 0.0, "turbofan": 0.0, "records": 0})
        row[r.machine.machine_type.value] += r.cost
        row["records"] += 1

    def followed_alert(r: MaintenanceRecord) -> bool:
        lead = timedelta(days=ALERT_LEAD_DAYS)
        return any(
            r.maintenance_date - lead <= d <= r.maintenance_date
            for d in alert_days.get(r.machine_id, [])
        )

    costs = Counter()
    for r in records:
        costs[r.machine_id] += r.cost
    names = {r.machine_id: r.machine.name for r in records}
    return MaintenanceAnalytics(
        records=len(records),
        total_cost=round(sum(r.cost for r in records), 2),
        median_cost=round(statistics.median(r.cost for r in records), 2) if records else None,
        monthly=[
            MonthlyCost(month=k, milling=round(v["milling"], 2),
                        turbofan=round(v["turbofan"], 2), records=v["records"])
            for k, v in sorted(monthly.items())
        ],
        top_machines_by_cost=_top(costs, names),
        followed_alert_share=(
            round(sum(map(followed_alert, records)) / len(records), 3) if records else None
        ),
        alert_lead_days=ALERT_LEAD_DAYS,
    )


@router.get("", response_model=Analytics)
def get_analytics(
    days: int = Query(90, ge=1, le=365), db: Session = Depends(get_db)
) -> Analytics:
    since = utcnow() - timedelta(days=days)
    alerts = list(
        db.scalars(
            select(Alert)
            .options(joinedload(Alert.machine))
            .where(Alert.ts >= since)
            .order_by(Alert.ts)
            .limit(MAX_ROWS)
        ).all()
    )
    records = list(
        db.scalars(
            select(MaintenanceRecord)
            .options(joinedload(MaintenanceRecord.machine))
            .where(MaintenanceRecord.maintenance_date >= since.date())
            .order_by(MaintenanceRecord.maintenance_date)
            .limit(MAX_ROWS)
        ).all()
    )
    # Alerts that could precede the window's first maintenance record too.
    lead_since = since - timedelta(days=ALERT_LEAD_DAYS)
    alert_days: dict[int, list[date]] = defaultdict(list)
    for machine_id, ts in db.execute(
        select(Alert.machine_id, Alert.ts).where(Alert.ts >= lead_since).limit(MAX_ROWS)
    ).all():
        alert_days[machine_id].append(ts.date())

    return Analytics(
        days=days,
        since=since,
        alerts=_alert_analytics(alerts, since),
        maintenance=_maintenance_analytics(records, alert_days, since.date()),
    )
