"""Isotonic calibration (ml/calibration.py) and the saved calibration artifact."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ml import calibration as K
from ml.paths import MODELS


def _overconfident_scores(n=4000, seed=0):
    """Raw scores whose true failure rate is the square of the score: too high everywhere."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < raw**2).astype(int)
    return raw, y


def test_fit_is_monotone_bounded_and_corrects_overconfidence():
    raw, y = _overconfident_scores()
    cal = K.fit(raw, y)
    grid = np.linspace(0, 1, 201)
    out = cal.apply(grid)
    assert np.all(np.diff(out) >= 0)  # ranking preserved
    assert out.min() >= 0 and out.max() <= 1
    assert cal.apply(0.5) == pytest.approx(0.25, abs=0.06)
    assert K.brier(cal.apply(raw), y) < K.brier(raw, y)


def test_round_trip_through_json():
    raw, y = _overconfident_scores(500)
    cal = K.fit(raw, y)
    again = K.Calibration.from_dict(json.loads(json.dumps(cal.to_dict())))
    assert np.allclose(again.apply([0.1, 0.5, 0.9]), cal.apply([0.1, 0.5, 0.9]))


def test_reliability_bins_cover_every_row():
    raw, y = _overconfident_scores(1000)
    rows = K.reliability(raw, y)
    assert sum(r["n"] for r in rows) == 1000
    assert all(0 <= r["observed_rate"] <= 1 for r in rows)


def test_brier_and_log_loss_by_hand():
    assert K.brier([0.0, 1.0], [0, 1]) == 0
    assert K.brier([0.5, 0.5], [0, 1]) == pytest.approx(0.25)
    assert K.log_loss([0.5, 0.5], [0, 1]) == pytest.approx(np.log(2))


def test_saved_calibration_corrects_the_low_end():
    """The planner's premise: raw 2-5% scores are really below the 2% break-even."""
    saved = json.loads((MODELS / "failure_classifier" / "calibration.json").read_text())
    cal = K.Calibration.from_dict(saved)
    assert np.all(np.diff(cal.y) >= 0) and np.all(np.diff(cal.x) >= 0)
    assert cal.apply(0.03) < 0.02
    report = saved["evaluation"]["test"]
    assert report["calibrated"]["brier"] < report["raw"]["brier"]
    cost = report["decision_cost"]
    assert cost["calibrated_at_break_even"] <= cost["raw_at_tuned_threshold"]
