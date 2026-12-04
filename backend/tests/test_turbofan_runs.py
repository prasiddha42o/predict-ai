"""Turbofan windowing: one run at a time, bounded, and honest about warm-up."""

from __future__ import annotations

from ml import cmapss as C


def _engine_rows(unit: int = 24):
    _, test, _ = C.load_subset("FD001")
    g = test[test["unit"] == unit].sort_values("cycle")
    return [
        {
            "cycle": int(r["cycle"]),
            "op_setting_1": r["op_setting_1"],
            "op_setting_2": r["op_setting_2"],
            "op_setting_3": r["op_setting_3"],
            "sensors": {f"sensor_{i}": r[f"sensor_{i}"] for i in range(1, 22)},
        }
        for r in g.to_dict("records")
    ]


def _new_engine(client) -> int:
    return client.post("/machines", json={"name": "E", "machine_type": "turbofan"}).json()["id"]


def test_warm_up_is_unknown_not_normal_and_raises_no_alerts(client):
    tid = _new_engine(client)
    for body in _engine_rows()[:29]:
        r = client.post(f"/machines/{tid}/score", json=body).json()
        assert r["status"] == "unknown"
        assert r["rul_cycles"] is None
    summary = next(m for m in client.get("/machines").json() if m["id"] == tid)
    assert summary["latest_status"] == "unknown"
    assert client.get("/alerts").json() == []


def test_rul_follows_the_new_run_after_the_replay_loops(client):
    tid = _new_engine(client)
    rows = _engine_rows()

    first_run = [client.post(f"/machines/{tid}/score", json=b).json() for b in rows]
    end_of_first_run = first_run[-1]["rul_cycles"]
    assert end_of_first_run is not None

    # Replay again from cycle 1: a new run. Its first 29 cycles have no full
    # window, so they must be "unknown" -- not a copy of the old run's RUL.
    second_run = [client.post(f"/machines/{tid}/score", json=b).json() for b in rows]
    assert all(p["status"] == "unknown" for p in second_run[:29])

    # Once a full window exists, predictions track the new run exactly as
    # they did the first time, instead of freezing on the old run's end.
    for a, b in zip(first_run[29:], second_run[29:], strict=True):
        assert abs(a["rul_cycles"] - b["rul_cycles"]) < 1e-3


def test_window_query_is_bounded(client, monkeypatch):
    from app import scoring

    tid = _new_engine(client)
    for body in _engine_rows()[:40]:
        client.post(f"/machines/{tid}/score", json=body)

    from app.db import SessionLocal

    db = SessionLocal()
    try:
        rows = scoring.current_run_readings(db, tid, window=30)
    finally:
        db.close()
    assert len(rows) == 30
    assert [r.cycle for r in rows] == list(range(11, 41))
