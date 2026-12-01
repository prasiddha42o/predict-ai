"""Model monitoring -- notebook 10 section 6, the label-free signals.

`GET /monitoring/drift` compares the fleet's recent inputs and outputs with
what the models were trained and validated on:

* feature drift -- PSI, KS distance and out-of-range share per feature,
  pooled across all machines of a type, against the training profile saved
  next to the model (`reference_profile.json`);
* prediction drift -- mean predicted failure probability, expected in the
  2-5% band notebook 10 set around the 3.4% failure base rate;
* anomaly rate -- share of readings above the Isolation Forest threshold,
  expected near its 5% design rate and alerted above 10%.

Pooled across the fleet on purpose: a single machine running at its own
setpoint is *always* narrower than the training population, so comparing one
machine against it would flag drift constantly and mean nothing.

The remaining signals in notebook 10's plan need labels (technician-confirmed
outcomes) or longer history than the retention window, and are not computed.
"""

from __future__ import annotations

import json
from datetime import timedelta
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import MODELS_DIR, get_settings
from app.db import get_db
from app.ml.registry import ModelRegistry, get_registry
from app.models import Machine, MachineType, Prediction, SensorReading, utcnow
from ml import data as D
from ml import monitoring as M

router = APIRouter(prefix="/monitoring", tags=["monitoring"])

#: Notebook 10: mean predicted failure probability outside this band for a
#: sustained period means the inputs shifted or the model degraded.
EXPECTED_FAILURE_PROBABILITY = (0.02, 0.05)
#: Notebook 10: alert when more than this share of readings is anomalous.
ANOMALY_RATE_ALERT = 0.10
#: Most recent readings considered per machine type, whatever the window.
MAX_ROWS = 50_000


@lru_cache(maxsize=None)
def _profile(model_dir: str) -> dict:
    return json.loads((MODELS_DIR / model_dir / "reference_profile.json").read_text())


def _recent(db: Session, model, machine_type: MachineType, cutoff, *cols):
    return db.execute(
        select(*cols)
        .join(Machine, Machine.id == model.machine_id)
        .where(Machine.machine_type == machine_type, model.ts >= cutoff)
        .order_by(model.id.desc())
        .limit(MAX_ROWS)
    ).all()


def _features_report(profile: dict, frame: pd.DataFrame) -> list[dict]:
    return [
        M.feature_drift(f, p, frame[f] if f in frame else [])
        for f, p in profile["features"].items()
    ]


def _rollup(statuses) -> str:
    return max(statuses, key=lambda s: M.STATUS_RANK.get(s, 0), default="insufficient_data")


def _milling(db: Session, cutoff, registry: ModelRegistry) -> dict:
    profile = _profile("failure_classifier")
    rows = _recent(db, SensorReading, MachineType.MILLING, cutoff, SensorReading.payload)
    frame = D.engineer_features(pd.DataFrame([r.payload for r in rows])) if rows else pd.DataFrame()
    features = _features_report(profile, frame)

    preds = _recent(
        db, Prediction, MachineType.MILLING, cutoff,
        Prediction.failure_probability, Prediction.explanation,
    )
    probs = [p.failure_probability for p in preds if p.failure_probability is not None]
    iso_t = registry.anomaly_detector.threshold
    iso_scores = [
        (p.explanation or {}).get("isoforest_score")
        for p in preds
        if (p.explanation or {}).get("isoforest_score") is not None
    ]
    ref = profile["predictions"]
    enough = len(probs) >= M.MIN_SAMPLES

    mean_p = sum(probs) / len(probs) if probs else None
    lo, hi = EXPECTED_FAILURE_PROBABILITY
    rate = sum(s > iso_t for s in iso_scores) / len(iso_scores) if iso_scores else None
    prediction_signals = {
        "mean_failure_probability": {
            "value": mean_p,
            "expected_range": [lo, hi],
            "reference": ref["mean_failure_probability"],
            "status": "insufficient_data" if not enough
            else ("stable" if lo <= mean_p <= hi else "shifted"),
        },
        "anomaly_rate": {
            "value": rate,
            "alert_above": ANOMALY_RATE_ALERT,
            "reference": ref["anomaly_rate"],
            "status": "insufficient_data" if not enough
            else ("stable" if rate <= ANOMALY_RATE_ALERT else "shifted"),
        },
    }
    statuses = [f["status"] for f in features] + [s["status"] for s in prediction_signals.values()]
    return {
        "reference": profile["source"],
        "n_readings": len(rows),
        "status": _rollup(statuses),
        "features": features,
        "predictions": prediction_signals,
    }


def _turbofan(db: Session, cutoff) -> dict:
    profile = _profile("rul_model")
    rows = _recent(db, SensorReading, MachineType.TURBOFAN, cutoff, SensorReading.payload)
    frame = pd.DataFrame([r.payload for r in rows]) if rows else pd.DataFrame()
    features = _features_report(profile, frame)
    return {
        "reference": profile["source"],
        "n_readings": len(rows),
        "status": _rollup(f["status"] for f in features),
        "features": features,
    }


@router.get("/drift")
def drift_report(
    hours: float = Query(1.0, gt=0, description="look-back window in hours"),
    db: Session = Depends(get_db),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    hours = min(hours, get_settings().history_retention_hours)
    now = utcnow()
    cutoff = now - timedelta(hours=hours)
    milling = _milling(db, cutoff, registry)
    turbofan = _turbofan(db, cutoff)
    return {
        "generated_at": now,
        "window_hours": hours,
        "status": _rollup([milling["status"], turbofan["status"]]),
        "thresholds": {
            "psi_moderate": M.PSI_MODERATE,
            "psi_shifted": M.PSI_SHIFTED,
            "out_of_range_alert": M.OUT_OF_RANGE_ALERT,
            "min_samples": M.MIN_SAMPLES,
        },
        "milling": milling,
        "turbofan": turbofan,
    }
