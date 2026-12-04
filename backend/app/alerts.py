"""Alert generation -- section 19 of the PRD: fire when a threshold is crossed.

An alert is an *episode*, not a reading: a machine sitting at 90% failure
probability for an hour produces one alert a technician can act on, not one
per sensor tick. Its lifecycle:

* **raised** when a reading first warrants an alert of that (machine, kind)
  and no unresolved one exists;
* **escalated** in place if the open alert is a WARNING and the situation is
  now CRITICAL (an engine's RUL dropping from 40 to 5 cycles) -- severity,
  message and timestamp updated, and any acknowledgement cleared, because a
  worse situation needs fresh attention;
* **acknowledged** by a person ("I'm on it") -- which does *not* close it. It
  used to: an acknowledged alert then re-fired on the very next reading while
  the condition persisted, and an unacknowledged one stayed "active" forever
  after the machine had recovered;
* **resolved** automatically after `RESOLVE_AFTER_CLEAR_READINGS` consecutive
  readings that no longer warrant it. Requiring several readings, not one,
  keeps a signal hovering at its threshold from raising and resolving an alert
  on alternate ticks.

Anomaly alerts need an anomaly: they fire only when the Isolation Forest or
the autoencoder actually crossed its own threshold. A reading can be CRITICAL
purely on failure probability while both detectors see nothing unusual; that
must not produce an "unusual sensor pattern" alert.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Alert, AlertKind, AlertSeverity, HealthStatus, Machine, Prediction, utcnow

#: Top SHAP-attributed feature -> what a technician should actually go check.
#: Grounded in the failure physics notebook 02 established, not guesses:
#: wear x torque drives overstrain, temp_diff drives heat dissipation, power
#: drives power failure.
_FAILURE_FEATURE_ACTIONS = {
    "wear_torque": "Inspect tool wear and torque load — overstrain risk.",
    "tool_wear_min": "Inspect tool wear and torque load — overstrain risk.",
    "temp_diff_k": "Inspect cooling and heat dissipation system.",
    "air_temp_k": "Inspect cooling and heat dissipation system.",
    "process_temp_k": "Inspect cooling and heat dissipation system.",
    "power_w": "Inspect drive power and rotational speed regulation.",
    "rotational_speed_rpm": "Inspect drive power and rotational speed regulation.",
    "torque_nm": "Inspect drive power and rotational speed regulation.",
    "type_ordinal": "Review product quality-tier tolerances.",
}

_DEFAULT_ACTION = "Inspect machine — contributing signal not conclusive."


#: Top SHAP *group* -> what to check. Groups (see explainability.json) are
#: preferred over single features: a power fault split across power_w,
#: torque_nm and rotational_speed_rpm reads as one cause, not three weak ones.
_FAILURE_GROUP_ACTIONS = {
    "power (torque x speed)": "Inspect drive power and rotational speed regulation.",
    "wear (wear x torque)": "Inspect tool wear and torque load — overstrain risk.",
    "thermal": "Inspect cooling and heat dissipation system.",
    "quality": "Review product quality-tier tolerances.",
}


def _failure_recommended_action(explanation: dict | None) -> str:
    groups = (explanation or {}).get("driver_groups") or []
    if groups and groups[0]["shap_value"] > 0:
        action = _FAILURE_GROUP_ACTIONS.get(groups[0]["group"])
        if action:
            return action
    drivers = (explanation or {}).get("failure_drivers") or []
    if not drivers:
        return _DEFAULT_ACTION
    top_feature = drivers[0]["feature"]
    return _FAILURE_FEATURE_ACTIONS.get(top_feature, _DEFAULT_ACTION)


_SEVERITY_RANK = {AlertSeverity.WARNING: 1, AlertSeverity.CRITICAL: 2}


#: Consecutive clear readings before an open alert resolves itself (~15 s at
#: the simulator's 3 s tick).
RESOLVE_AFTER_CLEAR_READINGS = 5


@dataclass
class AlertEvent:
    """Something that happened to an alert, for the live feed."""

    action: str  # raised | escalated | resolved | acknowledged
    alert: Alert


@dataclass
class _Finding:
    severity: AlertSeverity
    message: str
    recommended_action: str


def _open_alerts(db: Session, machine_id: int) -> dict[AlertKind, Alert]:
    """Unresolved alerts for a machine, newest per kind."""
    rows = db.scalars(
        select(Alert)
        .where(Alert.machine_id == machine_id, Alert.resolved_at.is_(None))
        .order_by(Alert.ts.desc(), Alert.id.desc())
    ).all()
    open_by_kind: dict[AlertKind, Alert] = {}
    for alert in rows:
        open_by_kind.setdefault(alert.kind, alert)
    return open_by_kind


def _raise_or_escalate(
    db: Session, machine: Machine, kind: AlertKind, finding: _Finding, existing: Alert | None
) -> AlertEvent | None:
    """Create a new alert, escalate an open lower-severity one, or just keep it open."""
    if existing is None:
        alert = Alert(
            machine_id=machine.id,
            machine=machine,
            ts=utcnow(),
            severity=finding.severity,
            kind=kind,
            message=finding.message,
            recommended_action=finding.recommended_action,
            acknowledged=False,
            clear_streak=0,
        )
        db.add(alert)
        return AlertEvent("raised", alert)
    existing.clear_streak = 0  # the condition is still there
    if _SEVERITY_RANK[finding.severity] > _SEVERITY_RANK[existing.severity]:
        existing.severity = finding.severity
        existing.message = finding.message
        existing.recommended_action = finding.recommended_action
        existing.ts = utcnow()
        existing.acknowledged = False
        existing.acknowledged_at = None
        return AlertEvent("escalated", existing)
    return None


#: (score key, threshold key, display name) for each anomaly detector whose
#: result the milling explanation records.
_ANOMALY_DETECTORS = [
    ("isoforest_score", "isoforest_threshold", "Isolation Forest"),
    ("autoencoder_score", "autoencoder_threshold", "autoencoder"),
]


def anomaly_detectors_flagged(explanation: dict | None) -> list[tuple[str, float, float]]:
    """Which anomaly detectors crossed their threshold: [(name, score, threshold)]."""
    explanation = explanation or {}
    flagged = []
    for score_key, threshold_key, name in _ANOMALY_DETECTORS:
        score, threshold = explanation.get(score_key), explanation.get(threshold_key)
        if score is not None and threshold is not None and score > threshold:
            flagged.append((name, float(score), float(threshold)))
    return flagged


def _findings(prediction: Prediction) -> dict[AlertKind, _Finding]:
    """The alerts this one prediction warrants, by kind."""
    findings: dict[AlertKind, _Finding] = {}
    if prediction.status in (HealthStatus.NORMAL, HealthStatus.UNKNOWN):
        return findings

    # Milling: the classifier predicted a failure. Always critical.
    if prediction.failure_probability is not None and prediction.status == HealthStatus.CRITICAL:
        findings[AlertKind.FAILURE_PROBABILITY] = _Finding(
            AlertSeverity.CRITICAL,
            f"Failure probability has reached {prediction.failure_probability * 100:.0f}%.",
            _failure_recommended_action(prediction.explanation),
        )

    # Milling: an anomaly detector actually fired. A warning on its own -- it
    # means "unlike normal operation", not "about to fail".
    flagged = anomaly_detectors_flagged(prediction.explanation)
    if flagged:
        signals = (prediction.explanation or {}).get("anomaly_signals") or []
        detail = " and ".join(
            f"{name} ({score:.3g} vs threshold {threshold:.3g})"
            for name, score, threshold in flagged
        )
        findings[AlertKind.ANOMALY_SCORE] = _Finding(
            AlertSeverity.WARNING,
            f"Unusual sensor pattern flagged by {detail}.",
            f"Inspect: {', '.join(signals[:3])}." if signals else _DEFAULT_ACTION,
        )

    # Turbofan: remaining useful life. Severity follows the RUL band, so a
    # warning escalates to critical as the engine approaches failure.
    if prediction.rul_cycles is not None:
        critical = prediction.status == HealthStatus.CRITICAL
        findings[AlertKind.RUL] = _Finding(
            AlertSeverity.CRITICAL if critical else AlertSeverity.WARNING,
            f"Estimated remaining useful life: {prediction.rul_cycles:.0f} cycles.",
            "Remove from service and inspect." if critical else "Schedule maintenance inspection.",
        )
    return findings


def evaluate_alerts(db: Session, machine: Machine, prediction: Prediction) -> list[AlertEvent]:
    """Raise, escalate or resolve this machine's alerts for one new prediction.

    Does not commit. Returns what changed, for the live feed.
    """
    findings = _findings(prediction)
    open_by_kind = _open_alerts(db, machine.id)
    events: list[AlertEvent] = []

    for kind, finding in findings.items():
        event = _raise_or_escalate(db, machine, kind, finding, open_by_kind.get(kind))
        if event is not None:
            events.append(event)

    # Open alerts this reading no longer supports ("unknown" counts as clear:
    # a replaced engine starting a new run has nothing wrong with it yet).
    for kind, alert in open_by_kind.items():
        if kind in findings:
            continue
        alert.clear_streak += 1
        if alert.clear_streak >= RESOLVE_AFTER_CLEAR_READINGS:
            alert.resolved_at = utcnow()
            events.append(AlertEvent("resolved", alert))

    return events


def event_message(event: AlertEvent) -> dict:
    """The /ws/live message for an alert event (same alert shape as GET /alerts)."""
    from app.schemas import AlertOut

    return {
        "type": "alert",
        "event": event.action,
        "alert": AlertOut.model_validate(event.alert).model_dump(mode="json"),
    }
