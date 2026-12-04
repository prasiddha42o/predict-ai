"""Input validation, the ingestion API key, and the readiness probe."""

from __future__ import annotations

import pytest

READING = {
    "air_temp_k": 298.1,
    "process_temp_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def _mill(client, quality="L") -> int:
    return client.post(
        "/machines", json={"name": "M", "machine_type": "milling", "quality_type": quality}
    ).json()["id"]


def _engine(client) -> int:
    return client.post("/machines", json={"name": "E", "machine_type": "turbofan"}).json()["id"]


def _turbofan_body(cycle=1, sensors=None):
    return {
        "cycle": cycle,
        "op_setting_1": 0.0,
        "op_setting_2": 0.0,
        "op_setting_3": 100.0,
        "sensors": sensors if sensors is not None else {f"sensor_{i}": 1.0 for i in range(1, 22)},
    }


# --------------------------------------------------------------------------- #
# Machines
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "body",
    [
        {"name": "", "machine_type": "milling", "quality_type": "L"},
        {"name": "x" * 121, "machine_type": "milling", "quality_type": "L"},
        {"name": "M", "machine_type": "milling", "quality_type": "ZZZ"},
        {"name": "M", "machine_type": "milling"},  # milling needs a tier
        {"name": "E", "machine_type": "turbofan", "quality_type": "L"},  # engines don't
        {"name": "M", "machine_type": "milling", "quality_type": "L", "extra": 1},
    ],
)
def test_invalid_machines_are_rejected(client, body):
    assert client.post("/machines", json=body).status_code == 422


# --------------------------------------------------------------------------- #
# Milling readings
# --------------------------------------------------------------------------- #


def test_reading_type_defaults_to_the_machines_tier(client):
    mid = _mill(client, "H")
    r = client.post(f"/machines/{mid}/score", json=READING)
    assert r.status_code == 201
    (reading,) = client.get(f"/machines/{mid}/readings").json()
    assert reading["payload"]["type"] == "H"


def test_reading_type_contradicting_the_machine_is_rejected(client):
    mid = _mill(client, "L")
    r = client.post(f"/machines/{mid}/score", json={**READING, "type": "H"})
    assert r.status_code == 422
    assert "contradicts" in r.text


@pytest.mark.parametrize(
    "override",
    [
        {"air_temp_k": -1e9},
        {"torque_nm": -5},
        {"rotational_speed_rpm": 1e7},
        {"sensor_typo": 1.0},
    ],
)
def test_implausible_or_unknown_milling_fields_are_rejected(client, override):
    mid = _mill(client)
    assert client.post(f"/machines/{mid}/score", json={**READING, **override}).status_code == 422


def test_nan_is_rejected_with_a_422_not_a_500(client):
    mid = _mill(client)
    raw = (
        '{"air_temp_k": NaN, "process_temp_k": 308.6, "rotational_speed_rpm": 1551,'
        ' "torque_nm": 42.8, "tool_wear_min": 0}'
    )
    r = client.post(
        f"/machines/{mid}/score", content=raw, headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert client.get(f"/machines/{mid}/readings").json() == []  # nothing stored


# --------------------------------------------------------------------------- #
# Turbofan readings
# --------------------------------------------------------------------------- #


def test_turbofan_reading_missing_a_sensor_is_rejected_and_not_stored(client):
    tid = _engine(client)
    sensors = {f"sensor_{i}": 1.0 for i in range(1, 21)}  # no sensor_21
    r = client.post(f"/machines/{tid}/score", json=_turbofan_body(sensors=sensors))
    assert r.status_code == 422
    assert "sensor_21" in r.text
    assert client.get(f"/machines/{tid}/readings").json() == []


def test_turbofan_unknown_sensor_and_bad_cycle_are_rejected(client):
    tid = _engine(client)
    sensors = {**{f"sensor_{i}": 1.0 for i in range(1, 22)}, "sensor_99": 1.0}
    r = client.post(f"/machines/{tid}/score", json=_turbofan_body(sensors=sensors))
    assert r.status_code == 422
    assert client.post(f"/machines/{tid}/score", json=_turbofan_body(cycle=0)).status_code == 422


def test_one_bad_reading_can_no_longer_break_scoring(client):
    """Before: a reading with no sensors was stored, then every later cycle 500'd."""
    tid = _engine(client)
    codes = []
    for cycle in range(1, 36):
        body = _turbofan_body(cycle, sensors={} if cycle == 5 else None)
        codes.append(client.post(f"/machines/{tid}/score", json=body).status_code)
    assert codes[4] == 422
    assert 500 not in codes


# --------------------------------------------------------------------------- #
# Maintenance and limits
# --------------------------------------------------------------------------- #


def _maintenance(**over):
    return {
        "machine_id": 1,
        "maintenance_date": "2026-06-01",
        "issue": "Excess tool wear",
        "action_taken": "Replaced tool",
        "technician": "A. Rai",
        "cost": 120.5,
        **over,
    }


def test_maintenance_for_unknown_machine_is_rejected(client):
    r = client.post("/maintenance", json=_maintenance(machine_id=9999))
    assert r.status_code == 422
    assert client.get("/maintenance").json() == []


@pytest.mark.parametrize("over", [{"cost": -5}, {"issue": "   "}, {"technician": ""}])
def test_invalid_maintenance_fields_are_rejected(client, over):
    mid = _mill(client)
    assert client.post("/maintenance", json=_maintenance(machine_id=mid, **over)).status_code == 422


@pytest.mark.parametrize("limit", [-1, 0, 1001])
def test_history_limit_is_bounded(client, limit):
    mid = _mill(client)
    assert client.get(f"/machines/{mid}/readings?limit={limit}").status_code == 422
    assert client.get(f"/machines/{mid}/predictions?limit={limit}").status_code == 422


# --------------------------------------------------------------------------- #
# API key and readiness
# --------------------------------------------------------------------------- #


@pytest.fixture()
def api_key(monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "api_key", "s3cret")
    return "s3cret"


def test_ingestion_requires_the_api_key_when_configured(client, api_key):
    body = {"name": "M", "machine_type": "milling", "quality_type": "L"}
    assert client.post("/machines", json=body).status_code == 401
    assert client.post("/machines", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    r = client.post("/machines", json=body, headers={"X-API-Key": api_key})
    assert r.status_code == 201
    mid = r.json()["id"]

    assert client.post(f"/machines/{mid}/score", json=READING).status_code == 401
    ok = client.post(f"/machines/{mid}/score", json=READING, headers={"X-API-Key": api_key})
    assert ok.status_code == 201

    # Reads and dashboard actions stay open.
    assert client.get("/machines").status_code == 200
    assert client.post("/maintenance", json=_maintenance(machine_id=mid)).status_code == 201


def test_ready_reports_each_dependency(client):
    r = client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["checks"] == {"database": "ok", "models": "ok", "simulator": "ok"}


def test_ready_is_503_when_the_simulator_has_died(client):
    import time

    from app.main import app

    task = app.state.simulator_task
    # The task lives on TestClient's event-loop thread; cancel it there.
    task.get_loop().call_soon_threadsafe(task.cancel)

    for _ in range(50):
        if app.state.simulator_task.done():
            break
        time.sleep(0.01)
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["simulator"] == "stopped"
