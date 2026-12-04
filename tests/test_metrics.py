"""Classifier metrics and the cost model, against hand-computed cases."""

from __future__ import annotations

import pytest

from ml.evaluation import metrics as M


def test_evaluate_counts_and_cost_by_hand():
    y = [1, 1, 0, 0, 0]
    p = [0.9, 0.4, 0.6, 0.1, 0.2]
    m = M.evaluate(y, p, threshold=0.5)
    # predicted positive: rows 0 and 2 -> tp=1, fp=1, fn=1, tn=2
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["cost"] == 1 * M.COST_FALSE_NEGATIVE + 1 * M.COST_FALSE_POSITIVE


def test_threshold_is_inclusive():
    assert M.evaluate([1, 0], [0.5, 0.1], threshold=0.5)["tp"] == 1


def test_min_cost_threshold_prefers_false_alarms_to_missed_failures():
    # Catching the positive at 0.3 costs one false alarm (0.35); missing it costs 500.
    y = [1, 0, 0, 1]
    p = [0.3, 0.35, 0.1, 0.8]
    t, cost = M.threshold_for_min_cost(y, p)
    assert t == pytest.approx(0.3)
    assert cost == M.COST_FALSE_POSITIVE


def test_threshold_for_recall_reaches_the_target():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    p = [0.9, 0.8, 0.7, 0.2, 0.6, 0.3, 0.1, 0.05]
    t = M.threshold_for_recall(y, p, target_recall=0.75)
    assert M.evaluate(y, p, threshold=t)["recall"] >= 0.75
    assert M.threshold_for_recall(y, p, target_recall=1.0) <= 0.2


def test_cost_ratio_sets_the_break_even_the_planner_uses():
    assert M.COST_FALSE_POSITIVE / M.COST_FALSE_NEGATIVE == pytest.approx(0.02)


def test_json_safe_turns_non_finite_numbers_into_null():
    """NaN/inf are not valid JSON; the metrics files must stay parseable."""
    out = M._json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": 2, "d": "x"})
    assert out == {"a": None, "b": [1.0, None], "c": 2, "d": "x"}
