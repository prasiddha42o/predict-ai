# backend

FastAPI service that serves the trained models under [`../models`](../models), runs the
live sensor simulator, raises and resolves alerts, and backs the dashboard. It imports
the research code in [`../ml`](../ml) directly, so a reading goes through the same
preprocessing the models were trained on.

## Run it

```bash
cd backend
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
cp .env.example .env                  # optional: SQLite by default
python -m app.seed                    # 24 demo machines + sample maintenance log
uvicorn app.main:app --reload         # http://localhost:8000, docs at /docs
```

The app migrates its own database on startup (`alembic upgrade head`, see
`app/migrations.py`). With Docker, see [`../docker`](../docker/README.md).

## Configuration

Environment variables (or `backend/.env`); see `app/config.py` and `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./predictai.db` | SQLAlchemy URL. Docker uses PostgreSQL 16. |
| `SIMULATOR_INTERVAL_SECONDS` | `3` | Seconds between simulated fleet ticks. |
| `SIMULATOR_RUN_WITHOUT_CLIENTS` | `true` | Keep scoring (and alerting) with no dashboard open. |
| `HISTORY_RETENTION_HOURS` | `24` | Readings/predictions older than this are pruned. Alerts and maintenance are kept. |
| `FRONTEND_ORIGIN` | `http://localhost:3000` | CORS origin of the dashboard. |
| `API_KEY` | unset | If set, `POST /machines` and `POST /machines/{id}/score` need `X-API-Key`. |
| `RUN_MIGRATIONS_ON_STARTUP` | `true` | The test suite turns this off. |
| `COST_UNPLANNED_FAILURE` | `5000` | Planner: cost of an unplanned failure. |
| `COST_PLANNED_MAINTENANCE` | `100` | Planner: cost of a planned visit. The default 50:1 ratio is the one the classifier's threshold was tuned with. |
| `PLANNING_HORIZON_CYCLES` | `30` | Planner: engine failure horizon. |

## API

Interactive docs at `/docs` (OpenAPI). Summary:

| Method & path | What it does |
|---|---|
| `GET /machines` | The fleet with each machine's latest status (one query). |
| `POST /machines` | Register a machine (`milling` or `turbofan`). API key. |
| `GET /machines/{id}`, `/readings`, `/predictions` | One machine and its recent history. |
| `POST /machines/{id}/score` | Store and score one reading; raises/resolves alerts. API key. |
| `POST /machines/{id}/what-if` | Score a hypothetical reading (milling) or sensor shift (turbofan). Stores nothing. |
| `GET /alerts` | Filter by `state` (active, acknowledged, open, resolved), `severity`, `kind`, `machine_id`; paged with `limit`/`offset`, total in `X-Total-Count`. |
| `POST /alerts/{id}/acknowledge` | "Someone is on it." Idempotent; the alert stays open until its condition clears. |
| `GET/POST /maintenance`, `DELETE /maintenance/{id}` | Technician maintenance log. |
| `GET /planner` | Fleet ranked by expected cost of leaving each machine running. Cost/horizon overridable per request. |
| `GET /analytics?days=` | Alert outcomes and maintenance cost trends. |
| `GET /monitoring/drift?hours=` | Feature and prediction drift against the training data. |
| `WS /ws/live` | Pushes every reading (`type: "tick"`) and every alert change (`type: "alert"`). |
| `GET /health`, `GET /ready` | Liveness; readiness (database, models, simulator task). |

## How it fits together

```
app/
├── main.py             app, lifespan (migrations + simulator task), CORS, health/ready
├── config.py           settings; puts the repo root on sys.path so `ml.*` imports work
├── models.py           SQLAlchemy models (UTC-aware timestamps throughout)
├── migrations.py       `alembic upgrade head`, adopting pre-Alembic databases
├── scoring.py          store -> score -> alerts -> commit, shared by REST and simulator
├── alerts.py           alert lifecycle: raise, escalate, auto-resolve after 5 clear readings
├── planner.py          expected-cost decision rule (calibrated risk x failure cost)
├── simulator.py        replays real AI4I rows and C-MAPSS run-to-failure engines
├── ws.py               simulator loop (off the event loop), WebSocket fan-out, pruning
├── ml/registry.py      loads every model once; xgboost is imported before torch (macOS libomp)
├── ml/inference_*.py   milling (XGBoost + SHAP, Isolation Forest, autoencoder), turbofan (RUL hybrid)
└── routers/            one module per resource above
```

Design notes worth knowing before changing things:

- **One scoring path.** The REST endpoint and the simulator both call
  `scoring.score_and_store`, so live and submitted readings cannot drift apart.
- **Alerts are episodes.** One alert per (machine, kind) until the condition clears for
  `RESOLVE_AFTER_CLEAR_READINGS` readings in a row; warnings escalate to critical in
  place. Acknowledging records attention, it does not close the alert.
- **Planner risk is calibrated.** Raw classifier probabilities are squeezed toward the
  middle; `models/failure_classifier/calibration.json` (fitted by
  `scripts/fit_calibration.py`) maps them to observed failure rates before they are
  multiplied by a cost. Alerts keep using the raw score and its tuned threshold.
- **No status is invented.** An engine without 30 cycles of history is `unknown`, not
  `normal`.

## Tests

```bash
pytest -q                                  # API, inference, alerts, planner, migrations (SQLite)
DATABASE_URL=postgresql://... python scripts/check_migrations.py   # migrations on PostgreSQL
ruff check ..                              # lint (config in ../ruff.toml)
```

`tests/conftest.py` forces an isolated temporary SQLite database, so the suite can never
touch a real one.
