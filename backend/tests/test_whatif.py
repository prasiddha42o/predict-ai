"""What-if scoring: same models and rules as a real reading, nothing stored."""

from __future__ import annotations

from ml import cmapss as C
from tests.test_api import CRITICAL_MILLING_READING
from tests.test_planner import NORMAL_MILLING_READING


def _mill(client):
    mid = client.post("/machines", json={"name": "Mill", "machine_type": "milling",
                                         "quality_type": "L"}).json()["id"]
    client.post(f"/machines/{mid}/score", json=NORMAL_MILLING_READING)
    return mid


def _counts(client, mid):
    return (len(client.get(f"/machines/{mid}/readings").json()),
            len(client.get(f"/machines/{mid}/predictions").json()),
            len(client.get("/alerts").json()))


def test_milling_what_if_scores_the_scenario_against_the_baseline(client):
    mid = _mill(client)
    before = _counts(client, mid)

    r = client.post(f"/machines/{mid}/what-if", json={"reading": CRITICAL_MILLING_READING})
    assert r.status_code == 200, r.text
    body = r.json()
    base, scen = body["baseline"], body["scenario"]
    assert base["status"] == "normal" and scen["status"] == "critical"
    assert scen["failure_risk"] > base["failure_risk"]
    assert scen["recommendation"] == "service_now" and base["recommendation"] != "service_now"
    assert scen["expected_failure_cost"] > base["expected_failure_cost"]
    assert scen["explanation"]["driver_groups"]  # same explanation a real reading gets
    assert scen["inputs"]["type"] == "L"

    assert _counts(client, mid) == before  # nothing stored, no alert raised


def test_milling_what_if_without_history_has_no_baseline(client):
    mid = client.post("/machines", json={"name": "New", "machine_type": "milling",
                                         "quality_type": "M"}).json()["id"]
    reading = {**NORMAL_MILLING_READING, "type": None}  # use the machine's own tier
    body = client.post(f"/machines/{mid}/what-if", json={"reading": reading}).json()
    assert body["baseline"] is None and body["scenario"]["inputs"]["type"] == "M"


def test_milling_what_if_validation(client):
    mid = _mill(client)
    post = lambda body: client.post(f"/machines/{mid}/what-if", json=body)  # noqa: E731
    assert post({}).status_code == 422
    assert post({"reading": {**CRITICAL_MILLING_READING, "torque_nm": -5}}).status_code == 422
    assert post({"reading": {**CRITICAL_MILLING_READING, "type": "H"}}).status_code == 422
    assert post({"reading": CRITICAL_MILLING_READING, "offsets_sd": {}}).status_code == 422
    assert client.post("/machines/999/what-if", json={}).status_code == 404


def _engine_with_history(client, cycles):
    eid = client.post("/machines", json={"name": "Engine", "machine_type": "turbofan"}).json()["id"]
    train, _, _ = C.load_subset("FD001")
    g = train[train["unit"] == 1].sort_values("cycle").head(cycles)
    for _, row in g.iterrows():
        client.post(f"/machines/{eid}/score", json={
            "cycle": int(row["cycle"]),
            "op_setting_1": row["op_setting_1"], "op_setting_2": row["op_setting_2"],
            "op_setting_3": row["op_setting_3"],
            "sensors": {f"sensor_{i}": row[f"sensor_{i}"] for i in range(1, 22)},
        })
    return eid


def test_turbofan_what_if_shifts_the_whole_window(client):
    eid = _engine_with_history(client, 60)
    before = _counts(client, eid)
    post = lambda offsets: client.post(f"/machines/{eid}/what-if", json={"offsets_sd": offsets})  # noqa: E731

    same = post({}).json()
    assert same["scenario"]["rul_cycles"] == same["baseline"]["rul_cycles"]
    assert {s["name"] for s in same["adjustable"]} >= {"sensor_11", "sensor_4"}
    assert all(not s["name"].startswith("op_") for s in same["adjustable"])

    # sensor_11 (static pressure) and sensor_4 rise as FD001 engines degrade:
    # pushing them up should shorten the predicted life.
    worse = post({"sensor_11": 3, "sensor_4": 3}).json()
    assert worse["scenario"]["rul_cycles"] < worse["baseline"]["rul_cycles"]
    sd = {s["name"]: s["sd"] for s in worse["adjustable"]}
    assert abs(worse["scenario"]["inputs"]["sensor_11"]
               - (worse["baseline"]["inputs"]["sensor_11"] + 3 * sd["sensor_11"])) < 1e-6
    assert _counts(client, eid) == before


def test_turbofan_what_if_validation(client):
    eid = _engine_with_history(client, 10)
    post = lambda body: client.post(f"/machines/{eid}/what-if", json=body)  # noqa: E731
    assert post({"offsets_sd": {}}).status_code == 409  # not enough history yet
    assert post({"offsets_sd": {"sensor_1": 1}}).status_code == 422  # dropped constant
    assert post({"offsets_sd": {"op_setting_1": 1}}).status_code == 422
    assert post({"offsets_sd": {"sensor_11": 50}}).status_code == 422
    assert post({"reading": CRITICAL_MILLING_READING}).status_code == 422
