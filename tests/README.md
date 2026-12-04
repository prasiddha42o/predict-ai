# tests

Unit tests for the research package [`ml/`](../ml), which both the notebooks and the
backend import:

| File | Covers |
|---|---|
| `test_data.py` | AI4I schema and class balance, engineered features against their physics, the frozen split (disjoint, complete, stratified, reproducible), the model feature matrix and its saved contract. |
| `test_metrics.py` | Confusion counts, cost and thresholds against hand-computed cases; NaN-safe metric files. |
| `test_cmapss.py` | RUL targets (train and truncated test), the engine-level split, sequence windows and padding, the NASA score's late-penalty asymmetry, constant-column detection. |
| `test_calibration.py` | Isotonic calibration: monotone, bounded, fixes over-confidence; the saved artifact's claims. |
| `test_rul_hybrid.py` | The stage gate, critical margin, interval coverage and failure-within-horizon probability. |

```bash
pytest -q tests          # from the repo root, with backend/requirements-dev.txt installed
```

The other suites:

- `backend/tests`: API contract, inference against training-time preprocessing, alert
  lifecycle, planner and analytics, what-if, simulator, migrations (`cd backend && pytest`).
- `frontend/__tests__`: fleet filtering/sorting and the status, alert and driver
  components (`cd frontend && npm test`).
- `docker/smoke_test.sh`: the whole stack, end to end.

CI (`.github/workflows/ci.yml`) runs all of them, plus ruff and a migration check on
PostgreSQL.
