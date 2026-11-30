"""Alert generation -- section 19 of the PRD: fire when a threshold is crossed.

Alerts fire on *transition*, not on every reading: a machine sitting at 90%
failure probability for an hour should produce one alert a technician can act
on, not one per sensor tick. The rule is simple -- if there is already an
unacknowledged alert of the same (machine, kind), don't create another one.
Acknowledging closes the episode and lets the next crossing raise a fresh one.

Two exceptions keep that deduplication from hiding anything:

* **Escalation.** If the open alert is a WARNING and the situation is now
  CRITICAL (an engine's RUL dropping from 40 to 5 cycles), the open alert is
  escalated in place -- severity, message and timestamp updated -- rather than
  the critical reading being swallowed by the earlier warning.
* **Anomaly alerts need an anomaly.** They fire only when the Isolation Forest
  or the autoencoder actually crossed its own threshold. A reading can be
  CRITICAL purely on failure probability while both detectors see nothing
  unusual; that must not produce an "unusual sensor pattern" alert.
"""

from __future__ import annotations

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


def _open_alert(db: Session, machine_id: int, kind: AlertKind) -> Alert | None:
    return db.scalar(
        select(Alert)
        .where(
            Alert.machine_id == machine_id,
            Alert.kind == kind,
            Alert.acknowledged.is_(False),
        )
        .order_by(Alert.ts.desc())
        .limit(1)
    )


def _raise_or_escalate(
    db: Session,
    machine: Machine,
    kind: AlertKind,
    severity: AlertSeverity,
    message: str,
    recommended_action: str,
) -> Alert | None:
    """Create a new alert, escalate an open lower-severity one, or do nothing.

    Returns the alert that was created or escalated, or None if an open alert
    of the same kind and at least this severity already covers it.
    """
    existing = _open_alert(db, machine.id, kind)
    if existing is None:
        alert = Alert(
            machine_id=machine.id,
            severity=severity,
            kind=kind,
            message=message,
            recommended_action=recommended_action,
        )
        db.add(alert)
        return alert
    if _SEVERITY_RANK[severity] > _SEVERITY_RANK[existing.severity]:
        existing.severity = severity
        existing.message = message
        existing.recommended_action = recommended_action
        existing.ts = utcnow()
        return existing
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


def maybe_create_alerts(db: Session, machine: Machine, prediction: Prediction) -> list[Alert]:
    """Create or escalate any alerts this prediction warrants. Does not commit."""
    changed: list[Alert] = []

    if prediction.status in (HealthStatus.NORMAL, HealthStatus.UNKNOWN):
        return changed

    def add(alert: Alert | None) -> None:
        if alert is not None:
            changed.append(alert)

    # Milling: the classifier predicted a failure. Always critical.
    if prediction.failure_probability is not None and prediction.status == HealthStatus.CRITICAL:
        add(
            _raise_or_escalate(
                db,
                machine,
                AlertKind.FAILURE_PROBABILITY,
                AlertSeverity.CRITICAL,
                f"Failure probability has reached {prediction.failure_probability * 100:.0f}%.",
                _failure_recommended_action(prediction.explanation),
            )
        )

    # Milling: an anomaly detector actually fired. A warning on its own -- it
    # means "unlike normal operation", not "about to fail".
    flagged = anomaly_detectors_flagged(prediction.explanation)
    if flagged:
        signals = (prediction.explanation or {}).get("anomaly_signals") or []
        detail = " and ".join(
            f"{name} ({score:.3g} vs threshold {threshold:.3g})" for name, score, threshold in flagged
        )
        add(
            _raise_or_escalate(
                db,
                machine,
                AlertKind.ANOMALY_SCORE,
                AlertSeverity.WARNING,
                f"Unusual sensor pattern flagged by {detail}.",
                f"Inspect: {', '.join(signals[:3])}." if signals else _DEFAULT_ACTION,
            )
        )

    # Turbofan: remaining useful life. Severity follows the RUL band, so a
    # warning escalates to critical as the engine approaches failure.
    if prediction.rul_cycles is not None:
        severity = (
            AlertSeverity.CRITICAL
            if prediction.status == HealthStatus.CRITICAL
            else AlertSeverity.WARNING
        )
        add(
            _raise_or_escalate(
                db,
                machine,
                AlertKind.RUL,
                severity,
                f"Estimated remaining useful life: {prediction.rul_cycles:.0f} cycles.",
                "Remove from service and inspect."
                if severity == AlertSeverity.CRITICAL
                else "Schedule maintenance inspection.",
            )
        )

    return changed
