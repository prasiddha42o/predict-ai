"""Alert lifecycle: raised -> (acknowledged) -> resolved when the machine reads clear,
pushed live over /ws/live, and browsable as history."""

from __future__ import annotations

import asyncio
import json

from alembic import command
from sqlalchemy import text

from app import ws
from app.alerts import RESOLVE_AFTER_CLEAR_READINGS, evaluate_alerts
from app.db import SessionLocal, engine
from app.migrations import alembic_config
from app.ml.registry import get_registry
from app.models import Alert, AlertKind, HealthStatus, Machine, MachineType, Prediction
from tests.test_api import CRITICAL_MILLING_READING
from tests.test_migrations import _wipe

NORMAL_MILLING_READING = {
    "air_temp_k": 298.1, "process_temp_k": 308.6, "rotational_speed_rpm": 1551,
    "torque_nm": 42.8, "tool_wear_min": 0, "type": "L",
}


def _engine(db) -> Machine:
    m = Machine(name="Engine A", machine_type=MachineType.TURBOFAN)
    db.add(m)
    db.commit()
    return m


def _rul(db, machine, rul, status) -> list[tuple[str, int]]:
    p = Prediction(machine_id=machine.id, rul_cycles=rul, status=status)
    db.add(p)
    db.flush()
    events = evaluate_alerts(db, machine, p)
    db.commit()
    return [(e.action, e.alert.id) for e in events]


def _clear(db, machine, n) -> list[tuple[str, int]]:
    events = []
    for _ in range(n):
        events += _rul(db, machine, 120, HealthStatus.NORMAL)
    return events


def test_alert_resolves_after_consecutive_clear_readings(client):
    db = SessionLocal()
    try:
        m = _engine(db)
        [(action, alert_id)] = _rul(db, m, 30, HealthStatus.WARNING)
        assert action == "raised"

        assert _clear(db, m, RESOLVE_AFTER_CLEAR_READINGS - 1) == []
        assert db.get(Alert, alert_id).state == "active"

        assert _clear(db, m, 1) == [("resolved", alert_id)]
        alert = db.get(Alert, alert_id)
        assert alert.state == "resolved" and alert.resolved_at is not None
    finally:
        db.close()


def test_a_reading_that_still_warrants_it_resets_the_clear_count(client):
    db = SessionLocal()
    try:
        m = _engine(db)
        _rul(db, m, 30, HealthStatus.WARNING)
        _clear(db, m, RESOLVE_AFTER_CLEAR_READINGS - 1)
        assert _rul(db, m, 32, HealthStatus.WARNING) == []  # still there: same alert
        assert _clear(db, m, RESOLVE_AFTER_CLEAR_READINGS - 1) == []
    finally:
        db.close()
    assert [a["state"] for a in client.get("/alerts").json()] == ["active"]


def test_recurrence_after_resolution_raises_a_new_alert(client):
    db = SessionLocal()
    try:
        m = _engine(db)
        [(_, first)] = _rul(db, m, 30, HealthStatus.WARNING)
        _clear(db, m, RESOLVE_AFTER_CLEAR_READINGS)
        [(action, second)] = _rul(db, m, 28, HealthStatus.WARNING)
    finally:
        db.close()
    assert action == "raised" and second != first
    states = {a["id"]: a["state"] for a in client.get("/alerts").json()}
    assert states == {first: "resolved", second: "active"}


def test_unknown_status_counts_as_clear(client):
    """A replaced engine starts a new run with no prediction yet: its old RUL alert closes."""
    db = SessionLocal()
    try:
        m = _engine(db)
        [(_, alert_id)] = _rul(db, m, 5, HealthStatus.CRITICAL)
        events = []
        for _ in range(RESOLVE_AFTER_CLEAR_READINGS):
            events += _rul(db, m, None, HealthStatus.UNKNOWN)
    finally:
        db.close()
    assert events == [("resolved", alert_id)]


def test_escalation_clears_the_acknowledgement(client):
    db = SessionLocal()
    try:
        m = _engine(db)
        machine_id = m.id
        [(_, alert_id)] = _rul(db, m, 40, HealthStatus.WARNING)
    finally:
        db.close()
    client.post(f"/alerts/{alert_id}/acknowledge")

    db = SessionLocal()
    try:
        m = db.get(Machine, machine_id)
        assert _rul(db, m, 5, HealthStatus.CRITICAL) == [("escalated", alert_id)]
    finally:
        db.close()
    (alert,) = client.get("/alerts").json()
    assert alert["severity"] == "critical"
    assert alert["state"] == "active" and alert["acknowledged_at"] is None


def test_acknowledge_records_when_and_is_idempotent(client):
    mid = client.post("/machines", json={"name": "Mill", "machine_type": "milling",
                                         "quality_type": "L"}).json()["id"]
    client.post(f"/machines/{mid}/score", json=CRITICAL_MILLING_READING)
    alert_id = client.get("/alerts").json()[0]["id"]

    first = client.post(f"/alerts/{alert_id}/acknowledge").json()
    again = client.post(f"/alerts/{alert_id}/acknowledge").json()
    assert first["acknowledged_at"] is not None
    assert again["acknowledged_at"] == first["acknowledged_at"]
    assert client.post("/alerts/9999/acknowledge").status_code == 404


def test_history_filters_and_paging(client):
    db = SessionLocal()
    try:
        a, b = _engine(db), _engine(db)
        b_id = b.id
        _rul(db, a, 30, HealthStatus.WARNING)
        _clear(db, a, RESOLVE_AFTER_CLEAR_READINGS)  # a's first alert resolved
        _rul(db, a, 5, HealthStatus.CRITICAL)        # a's second, open
        _rul(db, b, 30, HealthStatus.WARNING)        # b's, open
    finally:
        db.close()

    def ids(query):
        r = client.get(f"/alerts{query}")
        assert r.status_code == 200, r.text
        return len(r.json()), int(r.headers["x-total-count"])

    assert ids("") == (3, 3)
    assert ids("?state=open") == (2, 2)
    assert ids("?state=resolved") == (1, 1)
    assert ids("?state=active&severity=critical") == (1, 1)
    assert ids(f"?machine_id={b_id}") == (1, 1)
    assert ids("?kind=rul&limit=2") == (2, 3)
    assert ids("?limit=2&offset=2") == (1, 3)
    assert ids("?kind=anomaly_score") == (0, 0)
    assert client.get("/alerts?state=bogus").status_code == 422
    assert client.get("/alerts?limit=0").status_code == 422


def test_scoring_endpoint_pushes_new_alerts_live(client):
    mid = client.post("/machines", json={"name": "Mill", "machine_type": "milling",
                                         "quality_type": "L"}).json()["id"]
    with client.websocket_connect("/ws/live") as sock:
        client.post(f"/machines/{mid}/score", json=CRITICAL_MILLING_READING)
        # The simulator also ticks while a client is connected; skip its ticks.
        for _ in range(50):
            msg = sock.receive_json()
            if msg["type"] == "alert":
                break
    assert msg["event"] == "raised"
    assert msg["alert"]["machine_name"] == "Mill"
    assert msg["alert"]["state"] == "active"


def test_simulator_tick_broadcasts_ticks_then_alert_events(client, monkeypatch):
    mid = client.post("/machines", json={"name": "Mill", "machine_type": "milling",
                                         "quality_type": "L"}).json()["id"]

    class _Critical:
        def tick(self):
            return dict(CRITICAL_MILLING_READING)

    monkeypatch.setattr(ws, "_get_sim_state", lambda machine, db=None: _Critical())

    sent: list[dict] = []

    class _Sock:
        async def send_text(self, text):
            sent.append(json.loads(text))

    ws.manager._connections.clear()
    ws.manager._connections.add(_Sock())
    try:
        assert asyncio.run(ws.run_simulator_tick(get_registry())) == 1
    finally:
        ws.manager._connections.clear()

    assert sent[0]["type"] == "tick" and sent[0]["machine_id"] == mid
    alerts = [m for m in sent[1:] if m["type"] == "alert"]
    assert {m["alert"]["kind"] for m in alerts} >= {AlertKind.FAILURE_PROBABILITY.value}


def test_migration_closes_previously_acknowledged_alerts():
    """Under the old rules an acknowledged alert was a closed episode."""
    _wipe()
    try:
        command.upgrade(alembic_config(), "d5e2b7c9a410")
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO machines (id, name, machine_type, created_at) "
                              "VALUES (1, 'old', 'MILLING', '2026-01-01 00:00:00')"))
            for i, acked in ((1, True), (2, False)):
                conn.execute(
                    text("INSERT INTO alerts (id, machine_id, ts, severity, kind, message, "
                         "recommended_action, acknowledged) VALUES (:i, 1, "
                         "'2026-01-02 00:00:00', 'WARNING', 'RUL', 'm', 'a', :acked)"),
                    {"i": i, "acked": acked},
                )
        command.upgrade(alembic_config(), "head")
        with engine.connect() as conn:
            rows = dict(conn.execute(text("SELECT id, resolved_at FROM alerts")).all())
        assert rows[1] is not None and rows[2] is None
    finally:
        _wipe()
