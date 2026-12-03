"""Alert rules: one alert per episode, escalate on severity, resolve when clear,
anomaly alerts need an anomaly."""

from __future__ import annotations

from app.alerts import anomaly_detectors_flagged, evaluate_alerts
from app.db import SessionLocal
from app.models import AlertKind, AlertSeverity, HealthStatus, Machine, MachineType, Prediction


def _machine(db, machine_type=MachineType.TURBOFAN) -> Machine:
    m = Machine(name="M", machine_type=machine_type, quality_type="L")
    db.add(m)
    db.commit()
    return m


def _predict(db, machine, **fields) -> list:
    p = Prediction(machine_id=machine.id, **fields)
    db.add(p)
    db.flush()
    events = evaluate_alerts(db, machine, p)
    db.commit()
    return [e.alert for e in events if e.action in ("raised", "escalated")]


def _open_alerts(client):
    return client.get("/alerts?unacknowledged_only=true").json()


def test_rul_warning_escalates_to_critical_instead_of_being_swallowed(client):
    db = SessionLocal()
    try:
        engine = _machine(db)
        _predict(db, engine, rul_cycles=40, status=HealthStatus.WARNING)
        _predict(db, engine, rul_cycles=35, status=HealthStatus.WARNING)  # same episode
        changed = _predict(db, engine, rul_cycles=5, status=HealthStatus.CRITICAL)
        assert len(changed) == 1 and changed[0].severity == AlertSeverity.CRITICAL
    finally:
        db.close()

    alerts = _open_alerts(client)
    assert len(alerts) == 1  # escalated in place, not duplicated
    assert alerts[0]["severity"] == "critical"
    assert "5 cycles" in alerts[0]["message"]


def test_critical_does_not_downgrade_back_to_warning(client):
    db = SessionLocal()
    try:
        engine = _machine(db)
        _predict(db, engine, rul_cycles=5, status=HealthStatus.CRITICAL)
        changed = _predict(db, engine, rul_cycles=40, status=HealthStatus.WARNING)
    finally:
        db.close()
    assert changed == []
    assert [a["severity"] for a in _open_alerts(client)] == ["critical"]


def _milling_explanation(iso_score, ae_score):
    return {
        "failure_drivers": [{"feature": "wear_torque", "shap_value": 2.0, "pct": 60.0}],
        "anomaly_signals": ["torque_nm", "wear_torque", "power_w"],
        "isoforest_score": iso_score,
        "isoforest_threshold": 0.57,
        "autoencoder_score": ae_score,
        "autoencoder_threshold": 0.0012,
    }


def test_critical_failure_without_anomaly_raises_no_anomaly_alert(client):
    db = SessionLocal()
    try:
        mill = _machine(db, MachineType.MILLING)
        _predict(
            db, mill, failure_probability=0.9, anomaly_score=0.40,
            status=HealthStatus.CRITICAL, explanation=_milling_explanation(0.40, 0.0005),
        )
    finally:
        db.close()
    assert [a["kind"] for a in _open_alerts(client)] == [AlertKind.FAILURE_PROBABILITY.value]


def test_autoencoder_only_anomaly_is_reported_with_its_own_score(client):
    db = SessionLocal()
    try:
        mill = _machine(db, MachineType.MILLING)
        _predict(
            db, mill, failure_probability=0.01, anomaly_score=0.40,
            status=HealthStatus.WARNING, explanation=_milling_explanation(0.40, 0.005),
        )
    finally:
        db.close()
    (alert,) = _open_alerts(client)
    assert alert["kind"] == "anomaly_score" and alert["severity"] == "warning"
    assert "autoencoder" in alert["message"] and "Isolation Forest" not in alert["message"]
    assert alert["recommended_action"].startswith("Inspect: torque_nm")


def test_anomaly_detectors_flagged_handles_missing_explanation():
    assert anomaly_detectors_flagged(None) == []
    assert anomaly_detectors_flagged({"note": "insufficient history"}) == []


def test_unknown_status_never_alerts(client):
    db = SessionLocal()
    try:
        engine = _machine(db)
        assert _predict(db, engine, rul_cycles=None, status=HealthStatus.UNKNOWN) == []
    finally:
        db.close()
    assert _open_alerts(client) == []
