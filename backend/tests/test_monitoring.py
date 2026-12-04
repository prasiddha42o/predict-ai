"""Drift monitoring: the statistics, and the fleet-level endpoint."""

from __future__ import annotations

import numpy as np
import pytest

from app.db import SessionLocal
from app.models import HealthStatus, Machine, MachineType, Prediction, SensorReading
from app.routers.monitoring import _profile
from ml import data as D
from ml import monitoring as M

RNG = np.random.default_rng(42)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def test_identical_distribution_is_stable():
    ref = RNG.normal(0, 1, 20_000)
    profile = M.feature_profile(ref)
    cur = RNG.normal(0, 1, 5_000)
    assert M.psi(profile, cur) < 0.02
    assert M.ks_distance(profile, cur) < 0.03
    assert M.feature_drift("x", profile, cur)["status"] == "stable"


def test_mean_shift_within_range_is_shifted_not_out_of_range():
    profile = M.feature_profile(RNG.normal(0, 1, 20_000))
    cur = RNG.normal(0.8, 0.5, 5_000)  # shifted, but inside the training range
    report = M.feature_drift("x", profile, cur)
    assert report["psi"] > M.PSI_SHIFTED
    assert report["ks"] > 0.25
    assert report["out_of_range"] < M.OUT_OF_RANGE_ALERT
    assert report["status"] == "shifted"


def test_readings_beyond_training_range_are_out_of_range():
    profile = M.feature_profile(RNG.normal(0, 1, 20_000))
    report = M.feature_drift("x", profile, RNG.normal(4, 1, 5_000))
    assert report["status"] == "out_of_range"


def test_ks_handles_discrete_features():
    """Regression: a two-valued sensor reported KS 0.97 against its own distribution."""
    ref = RNG.choice([21.6, 21.61], size=20_000, p=[0.7, 0.3])
    profile = M.feature_profile(ref)
    same = RNG.choice([21.6, 21.61], size=5_000, p=[0.7, 0.3])
    assert M.ks_distance(profile, same) < 0.03
    flipped = RNG.choice([21.6, 21.61], size=5_000, p=[0.3, 0.7])
    assert M.ks_distance(profile, flipped) == pytest.approx(0.4, abs=0.03)


def test_ks_matches_scipy_for_continuous_data():
    from scipy import stats

    ref = RNG.normal(0, 1, 50_000)
    cur = RNG.normal(0.3, 1.2, 3_000)
    expected = stats.ks_2samp(ref, cur).statistic
    assert M.ks_distance(M.feature_profile(ref), cur) == pytest.approx(expected, abs=0.015)


def test_too_few_readings_are_not_judged():
    profile = M.feature_profile(RNG.normal(0, 1, 1_000))
    assert M.feature_drift("x", profile, [0.0] * 10)["status"] == "insufficient_data"


def test_saved_profiles_cover_every_monitored_feature():
    assert set(_profile("failure_classifier")["features"]) == set(
        D.SENSOR_COLS + ["temp_diff_k", "power_w", "wear_torque"]
    )
    from app.ml.registry import get_registry

    assert set(_profile("rul_model")["features"]) == set(get_registry().rul_model.features)


# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #


def _seed_milling(n: int, air_shift: float = 0.0, p: float = 0.03, iso: float = 0.4):
    rows = D.load_raw().sample(n, random_state=0)
    db = SessionLocal()
    try:
        m = Machine(name="M", machine_type=MachineType.MILLING, quality_type="L")
        db.add(m)
        db.flush()
        for r in rows.to_dict("records"):
            reading = SensorReading(
                machine_id=m.id,
                payload={
                    "air_temp_k": r["air_temp_k"] + air_shift,
                    "process_temp_k": r["process_temp_k"] + air_shift,
                    "rotational_speed_rpm": r["rotational_speed_rpm"],
                    "torque_nm": r["torque_nm"],
                    "tool_wear_min": r["tool_wear_min"],
                    "type": r["type"],
                },
            )
            db.add(reading)
            db.flush()
            db.add(Prediction(
                machine_id=m.id, reading_id=reading.id, failure_probability=p,
                status=HealthStatus.NORMAL, explanation={"isoforest_score": iso},
            ))
        db.commit()
    finally:
        db.close()


def test_empty_fleet_reports_insufficient_data(client):
    body = client.get("/monitoring/drift").json()
    assert body["milling"]["status"] == "insufficient_data"
    assert body["turbofan"]["status"] == "insufficient_data"


def test_training_like_fleet_is_stable(client):
    _seed_milling(600)
    body = client.get("/monitoring/drift").json()["milling"]
    assert body["n_readings"] == 600
    assert all(f["status"] in ("stable", "moderate") for f in body["features"]), body["features"]
    assert body["predictions"]["mean_failure_probability"]["status"] == "stable"
    assert body["predictions"]["anomaly_rate"]["status"] == "stable"


def test_recalibrated_temperature_sensor_is_flagged(client):
    _seed_milling(600, air_shift=8.0)  # every temperature reads 8 K high
    milling = client.get("/monitoring/drift").json()["milling"]
    features = {f["feature"]: f for f in milling["features"]}
    assert features["air_temp_k"]["status"] == "out_of_range"
    assert features["process_temp_k"]["status"] == "out_of_range"
    assert features["torque_nm"]["status"] in ("stable", "moderate")
    assert features["temp_diff_k"]["status"] in ("stable", "moderate")  # the gap is unchanged


@pytest.mark.parametrize("p, iso, signal", [(0.12, 0.4, "mean_failure_probability"),
                                             (0.03, 0.9, "anomaly_rate")])
def test_prediction_signals_flag_outside_expected_bands(client, p, iso, signal):
    _seed_milling(300, p=p, iso=iso)
    preds = client.get("/monitoring/drift").json()["milling"]["predictions"]
    assert preds[signal]["status"] == "shifted"


def test_window_is_capped_at_retention(client):
    assert client.get("/monitoring/drift?hours=1000").json()["window_hours"] == 24.0
    assert client.get("/monitoring/drift?hours=0").status_code == 422
