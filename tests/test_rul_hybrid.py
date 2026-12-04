"""Stage-aware RUL hybrid (ml/rul_hybrid.py) on synthetic predictions."""

from __future__ import annotations

import numpy as np
import pytest

from ml import rul_hybrid as H


def test_combine_gates_on_the_lstm_prediction():
    rul, used = H.combine([10, 80], [30, 70], switch_cycles=65)
    assert list(rul) == [10, 70] and list(used) == [True, False]


def test_fit_finds_the_gate_where_each_model_is_better():
    rng = np.random.default_rng(1)
    y = rng.uniform(0, 125, 3000)
    # LSTM: accurate near failure, noisy elsewhere. Ridge: the reverse.
    lstm = y + np.where(y < 40, rng.normal(0, 2, y.size), rng.normal(0, 8, y.size))
    ridge = y + np.where(y < 40, rng.normal(0, 15, y.size), rng.normal(0, 3, y.size))
    config, selection = H.fit(lstm, ridge, y)
    assert 25 <= config.switch_cycles <= 60
    assert len(selection) == len(H.SWITCH_GRID)
    best = min(r["nasa_score"] for r in selection)
    assert next(r for r in selection if r["switch_cycles"] == config.switch_cycles)[
        "nasa_score"] == best


def test_late_bias_near_failure_becomes_the_critical_margin():
    y = np.linspace(0, 125, 2000)
    late = y + 3.0  # always 3 cycles late
    config, _ = H.fit(late, late, y)
    assert config.critical_margin_cycles == pytest.approx(3.0, abs=0.1)
    early = y - 3.0
    assert H.fit(early, early, y)[0].critical_margin_cycles == 0  # never lowers the bar


def test_intervals_reach_their_coverage_and_stay_in_bounds():
    rng = np.random.default_rng(2)
    y = rng.uniform(0, 125, 4000)
    pred = np.clip(y + rng.normal(0, 8, y.size), 0, 125)
    config, _ = H.fit(pred, pred, y)
    assert H.interval_coverage(y, pred, config) == pytest.approx(0.8, abs=0.03)
    low, high = H.interval(pred, config)
    assert np.all(low >= 0) and np.all(high <= config.rul_cap) and np.all(low <= high)
    assert H.HybridConfig.from_dict(config.to_dict()) == config


def test_failure_probability_within_is_a_cdf():
    p = [H.failure_probability_within(h, 40, 30, 55)[0] for h in range(0, 126)]
    assert p[0] == 0 and p[-1] == 1 and all(a <= b for a, b in zip(p, p[1:], strict=False))
    assert p[30] == pytest.approx(0.1) and p[40] == pytest.approx(0.5)
