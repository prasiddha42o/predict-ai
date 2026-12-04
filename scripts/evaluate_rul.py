"""Re-evaluate the saved RUL models (LSTM vs Ridge window baseline) by degradation stage.

Usage:
    python scripts/evaluate_rul.py

Loads the artifacts notebook 07 saved under `models/rul_model/` -- it does
not retrain anything -- and scores both on the C-MAPSS FD001 test engines,
overall and per true-RUL stage, with a bootstrap interval on the RMSE gap.
Writes `reports/analysis/rul_stage_comparison.json` (not under
`reports/metrics/`, which holds one leaderboard row per model).

This exists because the headline comparison was misreported: the LSTM was
described as beating the Ridge baseline overall, when on the saved models
Ridge wins on RMSE, MAE and the NASA score. The real advantage of the LSTM is
narrower and more useful -- it is far more accurate in the last ~50 cycles of
life, which is exactly where the dashboard raises RUL alerts.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

import numpy as np  # noqa: E402

from ml import cmapss as C  # noqa: E402
from ml.evaluation.metrics import _json_safe  # noqa: E402
from ml.paths import REPORTS  # noqa: E402
from ml.rul_artifacts import load_saved_models, test_windows  # noqa: E402

N_BOOTSTRAP = 4000


def bootstrap_rmse_gap(y, a, b, seed=C.RANDOM_SEED) -> dict:
    """95% interval of RMSE(a) - RMSE(b), resampling engines."""
    rng = np.random.default_rng(seed)
    n = len(y)
    gaps = []
    for _ in range(N_BOOTSTRAP):
        i = rng.integers(0, n, n)
        gaps.append(
            np.sqrt(np.mean((a[i] - y[i]) ** 2)) - np.sqrt(np.mean((b[i] - y[i]) ** 2))
        )
    lo, mid, hi = np.percentile(gaps, [2.5, 50, 97.5])
    return {"median": float(mid), "ci95": [float(lo), float(hi)], "n_bootstrap": N_BOOTSTRAP}


def main() -> int:
    models = load_saved_models()
    X, y = test_windows(models)
    pred_lstm, pred_ridge = models.predict(X)

    result = {
        "dataset": "C-MAPSS FD001 test (last window per engine)",
        "n_engines": int(len(y)),
        "overall": {
            "lstm": C.regression_metrics(y, pred_lstm),
            "ridge_window": C.regression_metrics(y, pred_ridge),
        },
        "rmse_gap_lstm_minus_ridge": bootstrap_rmse_gap(y, pred_lstm, pred_ridge),
        "by_stage": {
            "lstm": C.metrics_by_stage(y, pred_lstm),
            "ridge_window": C.metrics_by_stage(y, pred_ridge),
        },
    }

    out = REPORTS / "analysis" / "rul_stage_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False) + "\n")

    def row(name, m):
        return (f"  {name:<14} rmse {m['rmse']:6.2f}  mae {m['mae']:6.2f}  "
                f"nasa {m['nasa_score']:8.1f}  n={m['n']}")

    print("Overall")
    print(row("LSTM", result["overall"]["lstm"]))
    print(row("Ridge window", result["overall"]["ridge_window"]))
    gap = result["rmse_gap_lstm_minus_ridge"]
    print(f"  RMSE(LSTM) - RMSE(Ridge): {gap['median']:+.2f}, 95% CI "
          f"[{gap['ci95'][0]:+.2f}, {gap['ci95'][1]:+.2f}]")
    stages = zip(result["by_stage"]["lstm"], result["by_stage"]["ridge_window"], strict=True)
    for s_l, s_r in stages:
        print(f"True RUL {s_l['stage']}")
        print(row("LSTM", s_l))
        print(row("Ridge window", s_r))
    print(f"\nWrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
