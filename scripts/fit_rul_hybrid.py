"""Fit the stage-aware RUL hybrid (LSTM near failure, Ridge elsewhere).

Usage:
    python scripts/fit_rul_hybrid.py

Uses notebook 07's saved models as they are -- nothing is retrained. The
gate, the critical-alert margin and the confidence intervals are fitted on
the 20 validation engines only (see ml/rul_hybrid.py); the test set is
scored once, afterwards, and its numbers are recorded but never used to
choose anything.

Writes `models/rul_model/hybrid_config.json`, which the backend loads.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml import cmapss as C  # noqa: E402
from ml import rul_hybrid as H  # noqa: E402
from ml.evaluation.metrics import _json_safe  # noqa: E402
from ml.rul_artifacts import RUL_DIR, load_saved_models, test_windows, validation_windows  # noqa: E402


def _summary(y, pred) -> dict:
    return {"overall": C.regression_metrics(y, pred), "by_stage": C.metrics_by_stage(y, pred)}


def main() -> int:
    models = load_saved_models()

    X_val, y_val = validation_windows(models)
    lstm_val, ridge_val = models.predict(X_val)
    config, selection = H.fit(lstm_val, ridge_val, y_val, rul_cap=models.cap)
    hybrid_val, _ = H.combine(lstm_val, ridge_val, config.switch_cycles)

    # --- the test set: scored once, after every choice above is fixed ------
    X_te, y_te = test_windows(models)
    lstm_te, ridge_te = models.predict(X_te)
    hybrid_te, used_lstm = H.combine(lstm_te, ridge_te, config.switch_cycles)

    out = {
        **config.to_dict(),
        "fitted_on": "C-MAPSS FD001 validation engines (notebook 07 engine split), all windows",
        "n_val_windows": int(len(y_val)),
        "selection_objective": "minimum NASA score on validation (tie-break: MAE)",
        "selection_table": [
            {k: r[k] for k in ("switch_cycles", "lstm_share", "rmse", "mae", "nasa_score")}
            for r in selection
        ],
        "caveat": (
            "Notebook 07 used these validation engines for the LSTM's early stopping, so "
            "validation is mildly optimistic for the LSTM. The test numbers below were "
            "computed once, after fitting, and were not used to choose anything."
        ),
        "validation": {
            "hybrid": C.regression_metrics(y_val, hybrid_val),
            "interval_coverage": H.interval_coverage(y_val, hybrid_val, config),
        },
        "test": {
            "n_engines": int(len(y_te)),
            "lstm_share": float(used_lstm.mean()),
            "hybrid": _summary(y_te, hybrid_te),
            "lstm": _summary(y_te, lstm_te),
            "ridge_window": _summary(y_te, ridge_te),
            "interval_coverage": H.interval_coverage(y_te, hybrid_te, config),
        },
    }
    path = RUL_DIR / "hybrid_config.json"
    path.write_text(json.dumps(_json_safe(out), indent=2, allow_nan=False) + "\n")

    t = out["test"]
    print(f"switch at LSTM < {config.switch_cycles:g} cycles; critical margin "
          f"+{config.critical_margin_cycles:g}; {config.coverage:.0%} intervals")
    print(f"{'test (100 engines)':<20} {'rmse':>7} {'mae':>7} {'nasa':>8} {'late':>6}")
    for name in ("hybrid", "lstm", "ridge_window"):
        m = t[name]["overall"]
        print(f"{name:<20} {m['rmse']:7.2f} {m['mae']:7.2f} {m['nasa_score']:8.1f} "
              f"{m['late_fraction']:6.2f}")
    print(f"interval coverage: validation {out['validation']['interval_coverage']:.2f}, "
          f"test {t['interval_coverage']:.2f} (target {config.coverage:.2f})")
    for s_h, s_l, s_r in zip(t["hybrid"]["by_stage"], t["lstm"]["by_stage"],
                             t["ridge_window"]["by_stage"], strict=True):
        print(f"  true RUL {s_h['stage']:<11} MAE hybrid {s_h['mae']:5.2f}  "
              f"lstm {s_l['mae']:5.2f}  ridge {s_r['mae']:5.2f}  (n={s_h['n']})")
    print(f"\nWrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
