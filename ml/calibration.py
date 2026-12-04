"""Probability calibration for the failure classifier.

The XGBoost probabilities rank machines well (ROC AUC 0.97) and average out
right (3.7% predicted vs a 3.4% failure rate), but they are squeezed toward
the middle. On the validation split:

    predicted 2-5%   -> 0.8% actually failed
    predicted 50-80% -> 86% actually failed

That is harmless for alerting, which uses a threshold chosen on validation
cost directly. It is not harmless for anything that multiplies the
probability by a cost: at the training cost ratio (50:1) the break-even
probability is 2%, so raw scores would send technicians to machines whose
real risk is under 1%.

Isotonic regression fitted on the validation split maps raw scores to
observed failure rates (monotone, so the ranking is unchanged). It is stored
as breakpoints and applied by linear interpolation -- no sklearn object to
pickle, and the backend loads it as plain JSON.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class Calibration:
    x: list[float]  # raw-probability breakpoints, increasing
    y: list[float]  # calibrated probability at each breakpoint

    def apply(self, p):
        """Calibrated probability for raw probability/probabilities `p`."""
        return np.interp(np.asarray(p, dtype=float), self.x, self.y)

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        return cls(x=[float(v) for v in d["x"]], y=[float(v) for v in d["y"]])

    def to_dict(self) -> dict:
        return asdict(self)


def fit(raw_prob, y_true) -> Calibration:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
    iso.fit(np.asarray(raw_prob, dtype=float), np.asarray(y_true, dtype=float))
    x = [0.0, *map(float, iso.X_thresholds_), 1.0]
    y = [float(iso.y_thresholds_[0]), *map(float, iso.y_thresholds_), float(iso.y_thresholds_[-1])]
    return Calibration(x=[round(v, 6) for v in x], y=[round(v, 6) for v in y])


def reliability(prob, y_true, bins=(0, 0.02, 0.05, 0.2, 0.5, 0.8, 1.0001)) -> list[dict]:
    """Mean predicted vs observed failure rate per probability band."""
    prob, y_true = np.asarray(prob, dtype=float), np.asarray(y_true, dtype=float)
    rows = []
    for lo, hi in pairwise(bins):
        m = (prob >= lo) & (prob < hi)
        if m.any():
            rows.append({"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()),
                         "mean_predicted": round(float(prob[m].mean()), 4),
                         "observed_rate": round(float(y_true[m].mean()), 4)})
    return rows


def brier(prob, y_true) -> float:
    prob, y_true = np.asarray(prob, dtype=float), np.asarray(y_true, dtype=float)
    return float(((prob - y_true) ** 2).mean())


def log_loss(prob, y_true, eps=1e-6) -> float:
    p = np.clip(np.asarray(prob, dtype=float), eps, 1 - eps)
    y = np.asarray(y_true, dtype=float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
