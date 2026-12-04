"""Unit tests for the `ml/` package -- run from the repo root: `pytest tests`.

The backend has its own suite (backend/tests) for the API and inference
service; these cover the research code both the notebooks and the backend
import: feature engineering, the frozen splits, metrics and the cost model,
C-MAPSS targets and windows, calibration and the RUL hybrid.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
