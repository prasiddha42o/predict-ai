"""Stage-aware RUL: the LSTM near failure, the Ridge window baseline elsewhere.

Notebook 07's saved models disagree about where they are good
(`scripts/evaluate_rul.py`): the LSTM is 2-4x more accurate in the last ~50
cycles of an engine's life, and clearly worse in mid-life (50-100 cycles),
where the linear window model is better. Neither wins everywhere.

The hybrid uses the LSTM's own prediction to decide: if the LSTM says the
engine is within `switch_cycles` of failure, trust the LSTM; otherwise use
Ridge. Three things are fitted, all on the 20 *validation* engines (never on
the test set), from every sliding window of their run-to-failure history:

* `switch_cycles` -- the gate, chosen to minimise the official C-MAPSS (NASA)
  score. That score penalises late predictions harder than early ones, which
  is the asymmetry that matters for maintenance (notebook 07 section 8).
* `critical_margin_cycles` -- near failure the models lean *late* (they say an
  engine has slightly more life than it does). Rather than shifting the
  reported number, the critical-alert threshold is raised by the median late
  bias observed on validation in that band.
* `intervals` -- an 80% range around each prediction: the 10th and 90th
  percentiles of (true - predicted) on validation, per predicted-RUL band,
  because error depends heavily on stage (notebook 07 section 9).

Caveat recorded with the fitted config: notebook 07 used the same validation
engines for the LSTM's early stopping, so validation is mildly optimistic for
the LSTM. The test set, scored once after fitting, is the honest check.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import pairwise

import numpy as np

from . import cmapss as C

#: Predicted-RUL bands for the confidence intervals. Narrow near failure,
#: where the models are accurate and decisions are made.
INTERVAL_BANDS = (0, 20, 50, 100, C.RUL_CAP + 1)

#: Central coverage of the reported range.
INTERVAL_COVERAGE = 0.80

#: Candidate gates. 0 = always Ridge; RUL_CAP + 1 = always LSTM.
SWITCH_GRID = tuple(range(0, C.RUL_CAP + 1, 5)) + (C.RUL_CAP + 1,)

#: Below this predicted RUL a turbofan is critical (before the margin).
CRITICAL_RUL_CYCLES = 20


@dataclass
class HybridConfig:
    switch_cycles: float
    critical_margin_cycles: float
    rul_cap: int
    coverage: float
    #: One entry per predicted-RUL band: {lo, hi, q_low, q_high}, where
    #: q_low/q_high are offsets added to the prediction.
    intervals: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "HybridConfig":
        return cls(
            switch_cycles=float(d["switch_cycles"]),
            critical_margin_cycles=float(d["critical_margin_cycles"]),
            rul_cap=int(d["rul_cap"]),
            coverage=float(d["coverage"]),
            intervals=list(d["intervals"]),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def combine(lstm_pred, ridge_pred, switch_cycles: float) -> tuple[np.ndarray, np.ndarray]:
    """Gate per prediction. Returns (rul, used_lstm) arrays."""
    lstm_pred = np.asarray(lstm_pred, dtype=float)
    ridge_pred = np.asarray(ridge_pred, dtype=float)
    used_lstm = lstm_pred < switch_cycles
    return np.where(used_lstm, lstm_pred, ridge_pred), used_lstm


def interval(pred, config: HybridConfig) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) of the reported range for each prediction, clipped to [0, cap]."""
    pred = np.atleast_1d(np.asarray(pred, dtype=float))
    low, high = pred.copy(), pred.copy()
    for band in config.intervals:
        mask = (pred >= band["lo"]) & (pred < band["hi"])
        low[mask] = pred[mask] + band["q_low"]
        high[mask] = pred[mask] + band["q_high"]
    return np.clip(low, 0, config.rul_cap), np.clip(high, 0, config.rul_cap)


def interval_coverage(y_true, pred, config: HybridConfig) -> float:
    low, high = interval(pred, config)
    y = np.asarray(y_true, dtype=float)
    return float(((y >= low) & (y <= high)).mean())


def fit(lstm_val, ridge_val, y_val, rul_cap: int = C.RUL_CAP) -> tuple[HybridConfig, list[dict]]:
    """Fit gate, margin and intervals on validation predictions.

    Returns the config and the gate-selection table (one row per candidate).
    """
    y_val = np.asarray(y_val, dtype=float)

    selection = []
    for s in SWITCH_GRID:
        pred, used = combine(lstm_val, ridge_val, s)
        selection.append(
            {"switch_cycles": s, "lstm_share": float(used.mean()),
             **C.regression_metrics(y_val, pred)}
        )
    best = min(selection, key=lambda r: (r["nasa_score"], r["mae"]))
    pred, _ = combine(lstm_val, ridge_val, best["switch_cycles"])

    near = pred < CRITICAL_RUL_CYCLES
    late_bias = float(np.median(pred[near] - y_val[near])) if near.any() else 0.0
    margin = round(max(late_bias, 0.0), 1)

    alpha = (1 - INTERVAL_COVERAGE) / 2
    pooled = np.quantile(y_val - pred, [alpha, 1 - alpha])
    intervals = []
    for lo, hi in pairwise(INTERVAL_BANDS):
        mask = (pred >= lo) & (pred < hi)
        resid = y_val[mask] - pred[mask]
        # Too few validation windows in a band for stable quantiles: fall back
        # to the pooled residuals rather than inventing a range.
        q_low, q_high = np.quantile(resid, [alpha, 1 - alpha]) if mask.sum() >= 20 else pooled
        intervals.append(
            {"lo": lo, "hi": hi, "q_low": round(float(q_low), 2),
             "q_high": round(float(q_high), 2), "n_val": int(mask.sum())}
        )

    config = HybridConfig(
        switch_cycles=float(best["switch_cycles"]),
        critical_margin_cycles=margin,
        rul_cap=rul_cap,
        coverage=INTERVAL_COVERAGE,
        intervals=intervals,
    )
    return config, selection


def failure_probability_within(horizon, pred, low, high, coverage: float = INTERVAL_COVERAGE):
    """P(true RUL <= horizon): the chance an engine fails within `horizon` cycles.

    Built from the three points the hybrid already reports -- the 10th
    percentile (`low`), the prediction (taken as the median) and the 90th
    percentile (`high`) -- joined linearly, with the tails extended at the
    neighbouring slope until they reach 0 and 1. A deliberately simple
    distribution: it only claims what the fitted interval supports.
    Vectorised over `pred`/`low`/`high`.
    """
    a = (1 - coverage) / 2
    pred, low, high = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (pred, low, high))
    tail = a / (0.5 - a)  # extend each tail by this fraction of its inner segment
    out = np.empty_like(pred)
    for i, (p, lo, hi) in enumerate(zip(pred, low, high, strict=True)):
        xs = np.array([lo - (p - lo) * tail, lo, p, hi, hi + (hi - p) * tail])
        xs = np.maximum.accumulate(xs + np.arange(5) * 1e-9)  # strictly increasing
        out[i] = np.interp(horizon, xs, [0.0, a, 0.5, 1 - a, 1.0])
    return out
