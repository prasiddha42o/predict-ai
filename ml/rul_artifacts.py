"""Load notebook 07's saved RUL artifacts and build its evaluation windows.

Shared by `scripts/evaluate_rul.py` and `scripts/fit_rul_hybrid.py`, so the
two can't disagree about which windows, features or scaling they score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import torch

from . import cmapss as C
from .paths import MODELS
from .training.rul_lstm import RULLSTM

RUL_DIR = MODELS / "rul_model"


@dataclass
class SavedRulModels:
    meta: dict
    lstm: RULLSTM
    scaler: Any
    ridge: Any

    @property
    def cap(self) -> int:
        return int(self.meta["rul_cap"])

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(LSTM, Ridge) predictions for scaled windows `X`, clipped to [0, cap]."""
        with torch.no_grad():
            lstm = self.lstm(torch.tensor(X, dtype=torch.float32)).numpy()
        ridge = self.ridge.predict(X.reshape(len(X), -1))
        return np.clip(lstm, 0, self.cap), np.clip(ridge, 0, self.cap)


def load_saved_models() -> SavedRulModels:
    torch.set_num_threads(1)  # see backend/app/ml/registry.py
    meta = json.loads((RUL_DIR / "model_metadata.json").read_text())
    checkpoint = torch.load(RUL_DIR / "model.pt", map_location="cpu", weights_only=False)
    lstm = RULLSTM.from_config(checkpoint["config"])
    lstm.load_state_dict(checkpoint["state_dict"])
    lstm.eval()
    return SavedRulModels(
        meta=meta,
        lstm=lstm,
        scaler=joblib.load(RUL_DIR / "scaler.pkl"),
        ridge=joblib.load(RUL_DIR / "ridge_baseline.pkl"),
    )


def _scaled(models: SavedRulModels, df):
    out = df.copy()
    feats = models.meta["features"]
    out[feats] = models.scaler.transform(out[feats])
    return out


def validation_windows(models: SavedRulModels) -> tuple[np.ndarray, np.ndarray]:
    """Every sliding window of notebook 07's 20 held-out validation engines."""
    train, _, _ = C.load_subset("FD001")
    _, val_units = C.split_units(train, val_fraction=0.2, seed=C.RANDOM_SEED)
    val = C.add_train_rul(train[train["unit"].isin(val_units)], cap=models.cap)
    X, y, _ = C.make_sequences(_scaled(models, val), models.meta["features"], models.meta["window"])
    return X, y


def test_windows(models: SavedRulModels) -> tuple[np.ndarray, np.ndarray]:
    """The last window of each of the 100 test engines -- notebook 07's test set."""
    _, test, truth = C.load_subset("FD001")
    test = C.add_test_rul(test, truth, cap=models.cap)
    X, y, _ = C.last_window_per_unit(
        _scaled(models, test), models.meta["features"], models.meta["window"]
    )
    return X, y
