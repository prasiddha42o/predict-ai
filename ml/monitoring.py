"""Input-drift statistics against a stored training reference.

Implements the label-free part of notebook 10's production monitoring plan:
feature drift (population stability index per feature, alert above 0.2),
plus a Kolmogorov-Smirnov distance and an out-of-range share.

The reference is a compact *profile* of the training data saved next to each
model (`reference_profile.json`, built by scripts/build_reference_profiles.py)
-- decile bin edges, 101 quantiles and the 0.5/99.5 percentiles per feature
-- so the serving process needs no training data to monitor itself.

PSI and KS measure *shape* change. They can't tell a harmless shift (all
readings still inside the range the model was trained on, just distributed
differently) from a dangerous one (readings the model has never seen, so it
is extrapolating). `out_of_range` measures the second directly, and the
status rules treat it as the more serious signal.
"""

from __future__ import annotations

import numpy as np

N_BINS = 10
N_QUANTILES = 101
#: Floor for empty bins in the PSI log ratio.
_EPS = 1e-4

#: PSI bands. < 0.1: stable. 0.1-0.2: moderate. > 0.2: shifted -- notebook
#: 10's alert threshold, and the conventional "significant" cut-off.
PSI_MODERATE = 0.1
PSI_SHIFTED = 0.2
#: Share of readings outside the training 0.5-99.5 percentile range above
#: which the models are judged to be extrapolating. 1% would be expected by
#: chance alone; 5% is not.
OUT_OF_RANGE_ALERT = 0.05

#: Fewer readings than this and the statistics are too noisy to report.
MIN_SAMPLES = 200


def feature_profile(values) -> dict:
    """Reference profile of one feature's training distribution."""
    x = np.asarray(values, dtype=float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
    inner = edges[1:-1]
    counts = np.bincount(np.searchsorted(inner, x, side="right"), minlength=len(inner) + 1)
    return {
        "inner_edges": [float(e) for e in inner],
        "ref_props": [float(c) / len(x) for c in counts],
        "quantiles": [float(q) for q in np.quantile(x, np.linspace(0, 1, N_QUANTILES))],
        "lo": float(np.quantile(x, 0.005)),
        "hi": float(np.quantile(x, 0.995)),
        "mean": float(x.mean()),
        "std": float(x.std()),
    }


def psi(profile: dict, values) -> float:
    """Population stability index of `values` against a reference profile."""
    x = np.asarray(values, dtype=float)
    inner = np.asarray(profile["inner_edges"])
    counts = np.bincount(np.searchsorted(inner, x, side="right"), minlength=len(inner) + 1)
    cur = np.clip(counts / len(x), _EPS, None)
    ref = np.clip(np.asarray(profile["ref_props"]), _EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _reference_cdf(profile: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference CDF just below and at each x, from the stored quantiles.

    Quantiles of a discrete or near-constant feature repeat (e.g. a sensor
    that only ever reads two values), so the CDF has jumps. At a value equal
    to a stored quantile the left and right limits differ; between quantiles
    the CDF is interpolated linearly. Resolution is one quantile step (1%).
    """
    q = np.asarray(profile["quantiles"])
    probs = np.linspace(0, 1, len(q))
    uq = np.unique(q)
    first = probs[np.searchsorted(q, uq, side="left")]  # F(v-) at each distinct value
    last = probs[np.searchsorted(q, uq, side="right") - 1]  # F(v) at each distinct value

    k = np.searchsorted(uq, x, side="right") - 1  # greatest distinct value <= x
    left = np.empty_like(x, dtype=float)
    right = np.empty_like(x, dtype=float)

    below, above = k < 0, k >= len(uq) - 1
    exact = ~below & (uq[np.clip(k, 0, len(uq) - 1)] == x)
    between = ~below & ~exact & ~above

    left[below] = right[below] = 0.0
    kk = k[exact]
    left[exact], right[exact] = first[kk], last[kk]
    kb = k[between]
    lo_v, hi_v = uq[kb], uq[kb + 1]
    frac = (x[between] - lo_v) / (hi_v - lo_v)
    left[between] = right[between] = last[kb] + frac * (first[kb + 1] - last[kb])
    beyond = above & ~exact
    left[beyond] = right[beyond] = 1.0
    return left, right


def ks_distance(profile: dict, values) -> float:
    """Max gap between the empirical CDF and the reference CDF.

    Compared on both sides of every distinct observed value, so features with
    repeated values are handled correctly. A distance, not a test: readings
    from one machine are autocorrelated, so a KS p-value would be wildly
    overconfident.
    """
    x = np.sort(np.asarray(values, dtype=float))
    u = np.unique(x)
    n = len(x)
    emp_left = np.searchsorted(x, u, side="left") / n
    emp_right = np.searchsorted(x, u, side="right") / n
    ref_left, ref_right = _reference_cdf(profile, u)
    return float(max(np.max(np.abs(emp_left - ref_left)), np.max(np.abs(emp_right - ref_right))))


def out_of_range_share(profile: dict, values) -> float:
    x = np.asarray(values, dtype=float)
    return float(((x < profile["lo"]) | (x > profile["hi"])).mean())


def feature_drift(name: str, profile: dict, values) -> dict:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < MIN_SAMPLES:
        return {"feature": name, "n": int(len(x)), "status": "insufficient_data"}
    p = psi(profile, x)
    oor = out_of_range_share(profile, x)
    if oor > OUT_OF_RANGE_ALERT:
        status = "out_of_range"
    elif p > PSI_SHIFTED:
        status = "shifted"
    elif p > PSI_MODERATE:
        status = "moderate"
    else:
        status = "stable"
    return {
        "feature": name,
        "n": int(len(x)),
        "psi": round(p, 4),
        "ks": round(ks_distance(profile, x), 4),
        "out_of_range": round(oor, 4),
        "mean": float(x.mean()),
        "ref_mean": profile["mean"],
        "status": status,
    }


#: Severity order for rolling feature statuses up into one.
STATUS_RANK = {"stable": 0, "insufficient_data": 0, "moderate": 1, "shifted": 2, "out_of_range": 3}
