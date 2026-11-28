"""Inference for NASA C-MAPSS-style "turbofan engine" readings.

Unlike the milling models, the RUL model consumes a *sequence*, not a single
snapshot: the last `bundle.window` cycles of one engine. Each reading is a
flat dict keyed by the same feature names in `bundle.features`
(`op_setting_1`, `op_setting_2`, `sensor_2`, `sensor_3`, ...) -- the constant
columns notebook 07 dropped are never part of the contract in the first
place, so there is nothing to filter out here.

The prediction is stage-aware (`ml/rul_hybrid.py`): the LSTM is used when it
says the engine is near failure, where it is far more accurate, and the Ridge
window model otherwise. Every prediction carries an 80% range fitted per
stage on validation engines, because "12 cycles" and "70 cycles" deserve very
different amounts of trust.
"""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import torch

from app.ml.registry import RulModelBundle
from ml import rul_hybrid

#: Below this many cycles remaining, notebook 07's stage analysis found the
#: tightest error (MAE ~2.7) -- close to failure, and close enough to trust.
#: Note the LSTM is *late* on every test engine in this band (mean +2.7
#: cycles; scripts/evaluate_rul.py), so the hybrid's fitted
#: `critical_margin_cycles` is added on top (see `status_for_rul`).
CRITICAL_RUL_CYCLES = rul_hybrid.CRITICAL_RUL_CYCLES

#: The "transition zone" notebook 07 found hardest to call: degradation has
#: started but is not yet obvious (MAE peaks here). Surfaced as a warning,
#: not a number to trust to the cycle.
WARNING_RUL_CYCLES = 50

#: See inference_milling._INFERENCE_LOCK: one forward pass at a time.
_INFERENCE_LOCK = threading.Lock()


def status_for_rul(rul_cycles: float, rul_cap: int, critical_margin: float = 0.0) -> str:
    """Health status for a RUL estimate.

    `critical_margin` raises the critical threshold to absorb the model's
    known late bias near failure, without changing the number it reports.
    """
    if rul_cycles >= rul_cap - 1:
        # At/near the cap: per the model's own known_limits, this means "no
        # degradation detected", not "125 cycles precisely".
        return "normal"
    if rul_cycles < CRITICAL_RUL_CYCLES + critical_margin:
        return "critical"
    if rul_cycles < WARNING_RUL_CYCLES:
        return "warning"
    return "normal"


def score_turbofan_window(readings: list[dict], bundle: RulModelBundle) -> dict:
    """Score the most recent `bundle.window` cycles of one turbofan engine.

    `readings` must be ordered oldest-to-newest and belong to one run of one
    engine (see `app.scoring.current_run_readings`). Returns
    `rul_cycles=None` and status "unknown" if fewer than `bundle.window`
    cycles are available -- the LSTM has no defined behaviour on a shorter
    sequence, so "not enough history yet" is the honest answer, not a padded
    guess.
    """
    if len(readings) < bundle.window:
        return {
            "rul_cycles": None,
            # Not "normal": with no prediction there is no evidence either way,
            # and a green badge would claim health we haven't measured.
            "status": "unknown",
            "explanation": {
                "note": f"insufficient history: {len(readings)}/{bundle.window} cycles observed"
            },
        }

    window = readings[-bundle.window :]
    raw = pd.DataFrame([{f: r[f] for f in bundle.features} for r in window])
    scaled = bundle.scaler.transform(raw).astype(np.float32)

    with _INFERENCE_LOCK, torch.no_grad():
        x = torch.tensor(scaled).unsqueeze(0)
        lstm_rul = float(np.clip(bundle.model(x).item(), 0, bundle.rul_cap))
        ridge_rul = (
            float(np.clip(bundle.ridge.predict(scaled.reshape(1, -1))[0], 0, bundle.rul_cap))
            if bundle.ridge is not None
            else None
        )

    explanation: dict = {"window_cycles": bundle.window, "rul_cap": bundle.rul_cap}
    hybrid = bundle.hybrid
    if hybrid is not None and ridge_rul is not None:
        combined, used_lstm = rul_hybrid.combine([lstm_rul], [ridge_rul], hybrid.switch_cycles)
        rul_cycles = float(combined[0])
        low, high = rul_hybrid.interval(rul_cycles, hybrid)
        margin = hybrid.critical_margin_cycles
        explanation.update(
            {
                "rul_model": "lstm" if bool(used_lstm[0]) else "ridge",
                "lstm_rul": lstm_rul,
                "ridge_rul": ridge_rul,
                "rul_low": float(low[0]),
                "rul_high": float(high[0]),
                "interval_coverage": hybrid.coverage,
                "critical_margin_cycles": margin,
            }
        )
    else:
        rul_cycles, margin = lstm_rul, 0.0
        explanation.update({"rul_model": "lstm", "lstm_rul": lstm_rul})

    at_cap = rul_cycles >= bundle.rul_cap - 1
    explanation["note"] = "no degradation detected (at cap)" if at_cap else None

    return {
        "rul_cycles": rul_cycles,
        "status": status_for_rul(rul_cycles, bundle.rul_cap, margin),
        "explanation": explanation,
    }
