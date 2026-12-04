"""Fit the failure classifier's probability calibration (ml/calibration.py).

Usage:
    python scripts/fit_calibration.py

Fitted on the frozen validation split only; the test split is scored once,
afterwards, and recorded. Nothing is retrained. Writes
`models/failure_classifier/calibration.json`, which the backend's maintenance
planner loads (alerts keep using the raw probability and its tuned threshold).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

from ml import calibration as K  # noqa: E402
from ml import data as D  # noqa: E402
from ml.evaluation.metrics import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE  # noqa: E402
from ml.paths import MODELS  # noqa: E402

MODEL_DIR = MODELS / "failure_classifier"


def _decision_cost(prob, y, threshold) -> float:
    act = prob >= threshold
    fn = int(((~act) & (y == 1)).sum())
    fp = int((act & (y == 0)).sum())
    return fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE


def main() -> int:
    features = json.loads((MODEL_DIR / "feature_config.json").read_text())["features"]
    model = xgb.XGBClassifier()
    model.load_model(MODEL_DIR / "model.json")
    tuned_threshold = json.loads((MODEL_DIR / "model_metadata.json").read_text())[
        "decision_threshold"
    ]

    df = D.engineer_features(D.load_raw())
    _, val, test = D.apply_split(df)
    X_val, y_val = D.xy(val, features)
    X_test, y_test = D.xy(test, features)
    raw_val = model.predict_proba(X_val)[:, 1]
    raw_test = model.predict_proba(X_test)[:, 1]

    cal = K.fit(raw_val, y_val)
    cal_test = cal.apply(raw_test)
    break_even = COST_FALSE_POSITIVE / COST_FALSE_NEGATIVE

    report = {
        "method": "isotonic regression on the validation split",
        "test": {
            "raw": {"brier": K.brier(raw_test, y_test), "log_loss": K.log_loss(raw_test, y_test),
                    "reliability": K.reliability(raw_test, y_test)},
            "calibrated": {"brier": K.brier(cal_test, y_test),
                           "log_loss": K.log_loss(cal_test, y_test),
                           "reliability": K.reliability(cal_test, y_test)},
            # Acting when expected failure cost exceeds the inspection cost:
            # calibrated p > break-even should cost about what the tuned raw
            # threshold does -- it is the same decision, derived from costs.
            "decision_cost": {
                "raw_at_tuned_threshold": _decision_cost(raw_test, y_test, tuned_threshold),
                "raw_at_break_even": _decision_cost(raw_test, y_test, break_even),
                "calibrated_at_break_even": _decision_cost(cal_test, y_test, break_even),
                "break_even_probability": break_even,
            },
        },
    }
    out = {**cal.to_dict(), "evaluation": report}
    (MODEL_DIR / "calibration.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
