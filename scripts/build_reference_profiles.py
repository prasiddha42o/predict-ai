"""Build the training-distribution profiles the drift monitor compares against.

Usage:
    python scripts/build_reference_profiles.py

Writes `reference_profile.json` next to the models it describes:

* models/failure_classifier/ -- AI4I *training split* (the rows the milling
  models were fitted on), the five sensors plus the three engineered
  features; and, from the *validation split*, the mean predicted failure
  probability and anomaly rate the models produce on data like their own.
* models/rul_model/ -- the 80 C-MAPSS FD001 training engines (notebook 07's
  engine split), every RUL-model feature.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
os.environ.setdefault("DATABASE_URL", "sqlite://")  # registry import needs settings

from app.ml.registry import get_registry  # noqa: E402  (xgboost before torch)

from ml import cmapss as C  # noqa: E402
from ml import data as D  # noqa: E402
from ml.monitoring import feature_profile  # noqa: E402
from ml.paths import MODELS  # noqa: E402
from ml.preprocessing.tabular import to_model_matrix  # noqa: E402

MILLING_FEATURES = D.SENSOR_COLS + ["temp_diff_k", "power_w", "wear_torque"]


def milling_profile() -> dict:
    df = D.engineer_features(D.load_raw())
    train, val, _ = D.apply_split(df)
    reg = get_registry()
    fc, iso = reg.failure_classifier, reg.anomaly_detector
    p_val = fc.model.predict_proba(to_model_matrix(val, fc.features))[:, 1]
    iso_val = -iso.model.score_samples(to_model_matrix(val, iso.features))
    return {
        "source": "AI4I 2020 training split",
        "n": int(len(train)),
        "features": {f: feature_profile(train[f]) for f in MILLING_FEATURES},
        "predictions": {
            "source": "AI4I 2020 validation split",
            "mean_failure_probability": float(p_val.mean()),
            "anomaly_rate": float((iso_val > iso.threshold).mean()),
        },
    }


def turbofan_profile() -> dict:
    meta = json.loads((MODELS / "rul_model" / "model_metadata.json").read_text())
    train, _, _ = C.load_subset("FD001")
    train_units, _ = C.split_units(train, val_fraction=0.2, seed=C.RANDOM_SEED)
    fit = train[train["unit"].isin(train_units)]
    return {
        "source": "C-MAPSS FD001 training engines (notebook 07 engine split)",
        "n": int(len(fit)),
        "features": {f: feature_profile(fit[f]) for f in meta["features"]},
    }


def main() -> int:
    for model_dir, profile in (
        ("failure_classifier", milling_profile()),
        ("rul_model", turbofan_profile()),
    ):
        path = MODELS / model_dir / "reference_profile.json"
        path.write_text(json.dumps(profile, indent=1, allow_nan=False) + "\n")
        print(f"Wrote {path.relative_to(ROOT)}  ({len(profile['features'])} features, "
              f"n={profile['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
