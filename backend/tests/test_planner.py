"""Maintenance planner: calibrated risk x cost, ranked; and the analytics summary."""

from __future__ import annotations

from datetime import date, timedelta
from itertools import pairwise

import numpy as np
import pytest

from app import planner
from app.alerts import RESOLVE_AFTER_CLEAR_READINGS, evaluate_alerts
from app.db import SessionLocal
from app.ml.registry import get_registry
from app.models import HealthStatus, Machine, MachineType, Prediction
from ml import rul_hybrid
from tests.test_api import CRITICAL_MILLING_READING

NORMAL_MILLING_READING = {
    "air_temp_k": 298.1, "process_temp_k": 308.6, "rotational_speed_rpm": 1551,
    "torque_nm": 42.8, "tool_wear_min": 0, "type": "L",
}
COSTS = planner.Costs(unplanned_failure=5000, planned_maintenance=100)


# --- decision rule ---------------------------------------------------------- #


def test_break_even_and_recommendations():
    assert COSTS.break_even_probability == pytest.approx(0.02)
    assert planner.recommendation(None, COSTS) == "no_estimate"
    assert planner.recommendation(0.03, COSTS) == "service_now"
    assert planner.recommendation(0.01, COSTS) == "monitor"
    assert planner.recommendation(0.001, COSTS) == "no_action"


def test_milling_risk_is_calibrated_and_smoothed_over_recent_readings():
    cal = get_registry().failure_classifier.calibration
    assert cal is not None
    # The headline finding: raw 2-5% scores are really under the 2% break-even.
    assert cal.apply(0.03) < COSTS.break_even_probability
    assert np.all(np.diff(cal.apply(np.linspace(0, 1, 101))) >= 0)  # ranking kept

    old_spike = [0.95] + [0.001] * planner.MILLING_SMOOTHING_READINGS
    assert planner.milling_failure_probability(old_spike, cal) < 0.01  # aged out
    assert planner.milling_failure_probability([], cal) is None
    assert planner.milling_failure_probability([0.5, 0.5], None) == 0.5  # uncalibrated


def test_rul_failure_probability_matches_the_reported_interval():
    p = lambda h: rul_hybrid.failure_probability_within(h, 40, 30, 55)[0]  # noqa: E731
    assert p(30) == pytest.approx(0.1)
    assert p(40) == pytest.approx(0.5)
    assert p(55) == pytest.approx(0.9)
    assert p(0) == 0.0 and p(125) == 1.0
    assert all(p(a) <= p(b) for a, b in pairwise(range(0, 101)))
    # degenerate range (prediction clipped at 0) still works
    assert rul_hybrid.failure_probability_within(5, 0, 0, 3)[0] == 1.0


def test_turbofan_probability_without_a_fitted_range_is_a_step():
    assert planner.turbofan_failure_probability(None, None, 30) is None
    assert planner.turbofan_failure_probability(20, {}, 30) == 1.0
    assert planner.turbofan_failure_probability(40, {}, 30) == 0.0


# --- /planner ------------------------------------------------------------------ #


def _mill(client, name):
    return client.post("/machines", json={"name": name, "machine_type": "milling",
                                          "quality_type": "L"}).json()["id"]


def test_plan_ranks_the_risky_machine_first(client):
    calm, risky = _mill(client, "Calm"), _mill(client, "Risky")
    engine = client.post("/machines", json={"name": "Engine", "machine_type": "turbofan"}).json()
    client.post(f"/machines/{calm}/score", json=NORMAL_MILLING_READING)
    client.post(f"/machines/{risky}/score", json=CRITICAL_MILLING_READING)

    plan = client.get("/planner").json()
    rows = plan["rows"]
    assert [r["machine_name"] for r in rows] == ["Risky", "Calm", "Engine"]
    assert rows[0]["recommendation"] == "service_now" and rows[0]["open_alerts"] >= 1
    assert rows[0]["net_saving_if_serviced"] > 0
    assert rows[1]["recommendation"] in ("no_action", "monitor")
    assert rows[2]["recommendation"] == "no_estimate"  # never scored: no number
    assert rows[2]["machine_id"] == engine["id"]
    assert plan["calibrated"] is True and plan["machines_to_service"] == 1
    assert plan["expected_saving_if_serviced"] == pytest.approx(rows[0]["net_saving_if_serviced"])


def test_cost_overrides_change_the_decision(client):
    risky = _mill(client, "Risky")
    client.post(f"/machines/{risky}/score", json=CRITICAL_MILLING_READING)
    expensive_visit = client.get("/planner?maintenance_cost=1000000").json()
    assert expensive_visit["rows"][0]["recommendation"] != "service_now"
    assert expensive_visit["cost_planned_maintenance"] == 1000000

    for bad in ("failure_cost=0", "maintenance_cost=-5", "horizon_cycles=0", "horizon_cycles=500"):
        assert client.get(f"/planner?{bad}").status_code == 422, bad


def test_plan_uses_last_maintenance_date(client):
    mid = _mill(client, "M")
    for days_ago in (40, 10):
        client.post("/maintenance", json={
            "machine_id": mid, "maintenance_date": str(date.today() - timedelta(days=days_ago)),
            "issue": "x", "action_taken": "y", "technician": "T", "cost": 50})
    (row,) = client.get("/planner").json()["rows"]
    assert row["last_maintenance_date"] == str(date.today() - timedelta(days=10))


# --- /analytics --------------------------------------------------------------- #


def test_analytics_alert_outcomes_and_maintenance_costs(client):
    db = SessionLocal()
    try:
        engine = Machine(name="Engine A", machine_type=MachineType.TURBOFAN)
        db.add(engine)
        db.commit()
        engine_id = engine.id

        def rul(value, status):
            p = Prediction(machine_id=engine.id, rul_cycles=value, status=status)
            db.add(p)
            db.flush()
            evaluate_alerts(db, engine, p)
            db.commit()

        rul(30, HealthStatus.WARNING)  # raised, then clears
        for _ in range(RESOLVE_AFTER_CLEAR_READINGS):
            rul(120, HealthStatus.NORMAL)
        rul(5, HealthStatus.CRITICAL)  # raised, stays open
    finally:
        db.close()

    open_id = client.get("/alerts?state=open").json()[0]["id"]
    client.post(f"/alerts/{open_id}/acknowledge")
    other = _mill(client, "Mill")
    today = date.today()
    for machine_id, cost in ((engine_id, 300.0), (other, 100.0)):
        client.post("/maintenance", json={
            "machine_id": machine_id, "maintenance_date": str(today), "issue": "x",
            "action_taken": "y", "technician": "T", "cost": cost})

    r = client.get("/analytics?days=30")
    assert r.status_code == 200, r.text
    a = r.json()
    rul_row = next(k for k in a["alerts"]["by_kind"] if k["kind"] == "rul")
    assert rul_row == {**rul_row, "raised": 2, "resolved": 1, "acknowledged": 1,
                       "active": 0, "resolved_unacknowledged": 1}
    assert rul_row["median_minutes_to_acknowledge"] is not None
    assert a["alerts"]["total"] == 2 and a["alerts"]["open"] == 1
    assert sum(d["warning"] + d["critical"] for d in a["alerts"]["daily"]) == 2
    assert a["alerts"]["top_machines"][0]["machine_name"] == "Engine A"

    m = a["maintenance"]
    assert m["records"] == 2 and m["total_cost"] == 400.0 and m["median_cost"] == 200.0
    assert m["monthly"][-1] == {"month": today.strftime("%Y-%m"), "milling": 100.0,
                                "turbofan": 300.0, "records": 2}
    assert all(row["records"] == 0 for row in m["monthly"][:-1])  # empty months kept
    assert m["top_machines_by_cost"][0]["value"] == 300.0
    assert m["followed_alert_share"] == 0.5  # only the engine had an alert before


def test_analytics_empty_and_bad_window(client):
    a = client.get("/analytics").json()
    assert a["alerts"]["total"] == 0 and a["maintenance"]["followed_alert_share"] is None
    assert len(a["alerts"]["daily"]) == 91
    assert len(a["maintenance"]["monthly"]) in (4, 5)  # every month the 90 days touch
    assert client.get("/analytics?days=0").status_code == 422
