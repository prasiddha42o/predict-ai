"""Simulator realism: run-to-failure engines, resume, calibrated milling, retention."""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from app import ws
from app.db import SessionLocal
from app.ml.registry import get_registry
from app.models import Machine, MachineType, Prediction, SensorReading, utcnow
from app.simulator import MillingSimState, TurbofanSimState, life_cycles, replay_units
from ml.paths import DATA_PROCESSED
from ml.preprocessing.tabular import to_model_matrix
from ml.training.autoencoder import reconstruction_error


def test_engines_replay_notebook_07s_held_out_validation_units():
    saved = json.loads((DATA_PROCESSED / "cmapss_fd001_split.json").read_text())
    assert list(replay_units()) == saved["val_units"]


def test_replayed_engine_degrades_all_the_way_to_critical(client):
    """Unlike the truncated test set, a replayed engine actually reaches failure."""
    tid = client.post("/machines", json={"name": "E", "machine_type": "turbofan"}).json()["id"]
    unit = replay_units()[0]
    sim = TurbofanSimState(unit=unit)
    last = None
    for _ in range(life_cycles(unit)):
        last = client.post(f"/machines/{tid}/score", json=sim.tick()).json()
    assert last["status"] == "critical"
    assert last["rul_cycles"] < 20


def _engine(db) -> Machine:
    m = Machine(name="E", machine_type=MachineType.TURBOFAN)
    db.add(m)
    db.commit()
    return m


def test_engine_replay_resumes_after_a_restart(client):
    db = SessionLocal()
    try:
        m = _engine(db)
        ws._sim_states.clear()
        state = ws._get_sim_state(m, db)
        cycles = []
        for _ in range(5):
            reading = state.tick()
            db.add(SensorReading(machine_id=m.id, cycle=reading["cycle"], payload={}))
            cycles.append(reading["cycle"])
        db.commit()

        ws._sim_states.clear()  # process restart: in-memory state is gone
        resumed = ws._get_sim_state(m, db).tick()
        assert resumed["cycle"] == cycles[-1] + 1
    finally:
        ws._sim_states.clear()
        db.close()


def test_new_engines_start_at_staggered_points_in_life(client):
    db = SessionLocal()
    try:
        starts = set()
        for _ in range(6):
            m = _engine(db)
            starts.add(ws._get_sim_state(m, db).tick()["cycle"])
        assert len(starts) > 1
    finally:
        ws._sim_states.clear()
        db.close()


def test_milling_fleet_is_mostly_healthy_and_tools_are_replaced_before_twf_window():
    reg = get_registry()
    fc, iso, ae = reg.failure_classifier, reg.anomaly_detector, reg.autoencoder
    tiers = ["L"] * 9 + ["M"] * 6 + ["H"] * 3
    rows = []
    for i, q in enumerate(tiers, start=1):
        sim = MillingSimState(quality_type=q, seed=i)
        rows += [sim.tick() for _ in range(1500)]
    df = pd.DataFrame(rows)
    assert df["tool_wear_min"].max() <= 200

    p = fc.model.predict_proba(to_model_matrix(df, fc.features))[:, 1]
    iso_s = -iso.model.score_samples(to_model_matrix(df, iso.features))
    ae_s = reconstruction_error(
        ae.model, ae.scaler.transform(to_model_matrix(df, ae.features).to_numpy(float))
    )
    critical = p >= fc.threshold
    warning = ~critical & ((iso_s > iso.threshold) | (ae_s > ae.threshold))
    assert 0.85 <= 1 - critical.mean() - warning.mean()  # normal
    assert 0.01 <= critical.mean() <= 0.10  # failures do happen, but rarely
    assert warning.mean() <= 0.10
    assert np.isfinite(df.to_numpy(dtype=object)[:, :5].astype(float)).all()


def test_simulator_runs_without_clients_only_when_enabled(monkeypatch):
    calls = 0

    async def fake_tick(registry):
        nonlocal calls
        calls += 1
        return 0

    monkeypatch.setattr(ws, "run_simulator_tick", fake_tick)
    monkeypatch.setattr(ws.settings, "simulator_interval_seconds", 0.01)
    ws.manager._connections.clear()

    async def run_for(seconds):
        task = asyncio.create_task(ws.simulator_loop())
        await asyncio.sleep(seconds)
        task.cancel()

    monkeypatch.setattr(ws.settings, "simulator_run_without_clients", False)
    asyncio.run(run_for(0.1))
    assert calls == 0

    monkeypatch.setattr(ws.settings, "simulator_run_without_clients", True)
    asyncio.run(run_for(0.1))
    assert calls >= 3


def test_prune_history_drops_old_rows_only(client):
    db = SessionLocal()
    try:
        m = _engine(db)
        old, new = utcnow() - timedelta(hours=30), utcnow()
        r_old = SensorReading(machine_id=m.id, ts=old, cycle=1, payload={})
        r_new = SensorReading(machine_id=m.id, ts=new, cycle=2, payload={})
        db.add_all([r_old, r_new])
        db.flush()
        db.add_all([
            Prediction(machine_id=m.id, reading_id=r_old.id, ts=old, status="normal"),
            Prediction(machine_id=m.id, reading_id=r_new.id, ts=new, status="normal"),
        ])
        db.commit()
    finally:
        db.close()

    assert ws.prune_history(retention_hours=24) == (1, 1)

    db = SessionLocal()
    try:
        assert [r.cycle for r in db.query(SensorReading).all()] == [2]
        assert db.query(Prediction).count() == 1
    finally:
        db.close()
