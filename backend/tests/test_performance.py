"""Inference performance and concurrency guarantees."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import shap
import torch

from app import ws
from app.ml.inference_milling import score_milling_reading
from app.ml.registry import get_registry

BACKEND_DIR = Path(__file__).resolve().parents[1]

READING = {
    "air_temp_k": 302.5,
    "process_temp_k": 312.0,
    "rotational_speed_rpm": 1350,
    "torque_nm": 62.0,
    "tool_wear_min": 220,
    "type": "L",
}


def test_shap_explainer_is_built_once_not_per_reading(monkeypatch):
    registry = get_registry()
    assert registry.failure_classifier.explainer is not None

    def boom(*args, **kwargs):
        raise AssertionError("TreeExplainer rebuilt during scoring")

    monkeypatch.setattr(shap, "TreeExplainer", boom)
    result = score_milling_reading(READING, registry)
    assert result["explanation"]["failure_drivers"]


def test_torch_runs_single_threaded():
    get_registry()
    assert torch.get_num_threads() == 1


def test_batched_lstm_after_xgboost_and_sklearn_does_not_hang():
    """Regression: with torch's default thread pool this deadlocked on macOS."""
    script = textwrap.dedent(
        """
        import os, sys
        os.environ["DATABASE_URL"] = "sqlite://"
        sys.path.insert(0, %r)
        from app.ml.registry import get_registry  # imports xgboost before torch
        import torch
        from ml import data as D
        from ml.preprocessing.tabular import to_model_matrix
        reg = get_registry()
        df = D.engineer_features(D.load_raw())
        reg.failure_classifier.model.predict_proba(to_model_matrix(df, reg.failure_classifier.features))
        reg.anomaly_detector.model.score_samples(to_model_matrix(df, reg.anomaly_detector.features))
        b = reg.rul_model
        with torch.no_grad():
            b.model(torch.randn(100, b.window, len(b.features)))
        print("done")
        """
        % str(BACKEND_DIR)
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "done" in out.stdout


def test_concurrent_scoring_matches_sequential():
    registry = get_registry()
    readings = [{**READING, "torque_nm": 30 + i} for i in range(24)]
    sequential = [score_milling_reading(r, registry)["failure_probability"] for r in readings]
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel = list(
            pool.map(lambda r: score_milling_reading(r, registry)["failure_probability"], readings)
        )
    assert parallel == sequential


def test_simulator_tick_does_not_block_the_event_loop(monkeypatch):
    """Scoring runs on a worker thread; other coroutines keep running meanwhile."""

    def slow_tick(registry):
        time.sleep(0.5)  # stands in for a fleet's worth of blocking DB + inference work
        return []

    monkeypatch.setattr(ws, "_tick_all_machines", slow_tick)

    async def main():
        gaps = []

        async def heartbeat():
            last = time.perf_counter()
            for _ in range(40):
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        await asyncio.gather(ws.run_simulator_tick(get_registry()), heartbeat())
        return max(gaps)

    assert asyncio.run(main()) < 0.2
