"""Stage-aware RUL: fitted on validation only, served exactly as evaluated."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.ml.inference_turbofan import score_turbofan_window, status_for_rul
from app.ml.registry import get_registry
from ml import cmapss as C
from ml import rul_hybrid as H
from ml.rul_artifacts import RUL_DIR, load_saved_models, validation_windows

SAVED = json.loads((RUL_DIR / "hybrid_config.json").read_text())


def test_gate_selection_finds_where_each_model_is_better():
    """Synthetic: model A is exact below 40 cycles, model B exact above it."""
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 125, 5000)
    lstm = np.where(y < 40, y, y + rng.normal(0, 25, y.size))
    ridge = np.where(y < 40, y + rng.normal(0, 25, y.size), y)
    config, _ = H.fit(np.clip(lstm, 0, 125), np.clip(ridge, 0, 125), y)
    assert 30 <= config.switch_cycles <= 50


def test_saved_config_is_reproducible_from_validation_engines_alone():
    models = load_saved_models()
    X, y = validation_windows(models)
    lstm, ridge = models.predict(X)
    config, _ = H.fit(lstm, ridge, y, rul_cap=models.cap)
    assert config.switch_cycles == SAVED["switch_cycles"]
    assert config.critical_margin_cycles == SAVED["critical_margin_cycles"]
    assert config.intervals == SAVED["intervals"]


def test_backend_serves_exactly_the_evaluated_hybrid():
    """Scoring each test engine through the API path reproduces the recorded test metrics."""
    bundle = get_registry().rul_model
    assert bundle.hybrid is not None
    _, test, truth = C.load_subset("FD001")
    preds, lows, highs = [], [], []
    for _unit, g in test.sort_values("cycle").groupby("unit"):
        rows = g[bundle.features].to_dict("records")
        if len(rows) < bundle.window:  # the script front-pads these; the API won't guess
            rows = [rows[0]] * (bundle.window - len(rows)) + rows
        out = score_turbofan_window(rows, bundle)
        preds.append(out["rul_cycles"])
        lows.append(out["explanation"]["rul_low"])
        highs.append(out["explanation"]["rul_high"])
    y = np.minimum(np.asarray(truth, dtype=float), bundle.rul_cap)
    got = C.regression_metrics(y, preds)
    want = SAVED["test"]["hybrid"]["overall"]
    assert got["rmse"] == pytest.approx(want["rmse"], abs=1e-3)
    assert got["nasa_score"] == pytest.approx(want["nasa_score"], rel=1e-4)
    assert all(lo <= p <= hi for lo, p, hi in zip(lows, preds, highs, strict=True))


def test_hybrid_beats_both_parents_on_the_recorded_test_set():
    t = SAVED["test"]
    for metric in ("rmse", "mae", "nasa_score"):
        assert t["hybrid"]["overall"][metric] <= t["lstm"]["overall"][metric]
        assert t["hybrid"]["overall"][metric] <= t["ridge_window"]["overall"][metric]
    assert abs(t["interval_coverage"] - SAVED["coverage"]) <= 0.10


def test_critical_margin_raises_the_threshold_without_changing_the_number():
    assert status_for_rul(20.5, rul_cap=125) == "warning"
    assert status_for_rul(20.5, rul_cap=125, critical_margin=1.3) == "critical"
    assert status_for_rul(124.5, rul_cap=125, critical_margin=1.3) == "normal"


def test_prediction_explanation_reports_model_and_range():
    bundle = get_registry().rul_model
    _, test, _ = C.load_subset("FD001")
    rows = test[test["unit"] == 24].sort_values("cycle")[bundle.features].to_dict("records")
    exp = score_turbofan_window(rows, bundle)["explanation"]
    assert exp["rul_model"] in ("lstm", "ridge")
    assert exp["rul_low"] <= exp["rul_high"]
    assert {"lstm_rul", "ridge_rul", "interval_coverage", "critical_margin_cycles"} <= exp.keys()
