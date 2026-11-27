"""Metric files must be valid JSON; stage metrics must partition correctly."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ml import cmapss as C
from ml.evaluation import metrics as M

ROOT = Path(__file__).resolve().parents[2]


def _strict_load(text: str):
    def reject(token):
        raise ValueError(f"non-standard JSON constant {token}")

    return json.loads(text, parse_constant=reject)


def test_record_writes_null_not_nan(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "METRICS", tmp_path)
    M.record("RUL model", "test", {"rmse": 14.2, "pr_auc": float("nan"),
                                   "recall": np.float32("inf")})
    (path,) = tmp_path.glob("*.json")
    data = _strict_load(path.read_text())
    assert data["rmse"] == 14.2 and data["pr_auc"] is None and data["recall"] is None


def test_leaderboard_still_reads_null_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "METRICS", tmp_path)
    M.record("Classifier", "test", {"pr_auc": 0.9, "recall": 0.8})
    M.record("Regressor", "test", {"rmse": 14.2, "pr_auc": float("nan")})
    board = M.leaderboard("test")
    assert board["model"].tolist() == ["Classifier", "Regressor"]
    assert math.isnan(board.loc[1, "pr_auc"])


@pytest.mark.parametrize(
    "path", sorted((ROOT / "reports").glob("*/*.json")), ids=lambda p: p.name
)
def test_committed_report_files_are_strict_json(path):
    _strict_load(path.read_text())


def test_metrics_by_stage_partitions_engines():
    y = np.array([5, 15, 30, 70, 120, 125])
    pred = y + 1
    stages = C.metrics_by_stage(y, pred)
    assert [s["stage"] for s in stages] == ["[0, 20)", "[20, 50)", "[50, 100)", "[100, 126)"]
    assert sum(s["n"] for s in stages) == len(y)
    assert all(s["late_fraction"] == 1.0 and s["mae"] == 1.0 for s in stages)
