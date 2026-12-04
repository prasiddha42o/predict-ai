# docker

The full stack in one command: PostgreSQL 16, the FastAPI backend (with the live
simulator) and the Next.js dashboard.

```bash
cd docker
docker compose up --build
docker compose exec backend python -m app.seed     # 24 demo machines
```

Dashboard at http://localhost:3000, API at http://localhost:8000 (docs at `/docs`).

| Service | Image / build | Notes |
|---|---|---|
| `db` | `postgres:16-alpine` | Data in the `db_data` volume. |
| `backend` | `backend/Dockerfile`, built from the repo root | Needs `ml/`, `models/` and the AI4I + C-MAPSS FD001 data files; migrates the database on start. CPU-only PyTorch. |
| `frontend` | `frontend/Dockerfile` | `NEXT_PUBLIC_*` URLs are build arguments. |

Options (environment variables when running `docker compose`):

- `API_KEY=...` protects the ingestion endpoints (`POST /machines`, `POST .../score`).
- `API_PORT` / `WEB_PORT` change the host ports (default 8000 / 3000), e.g. to run next
  to local dev servers.

`docker compose down` stops the stack and keeps the data. **`docker compose down -v`
also deletes the database volume**: every machine, alert and maintenance record.

## Smoke test

```bash
docker/smoke_test.sh                                # or: API_PORT=8100 WEB_PORT=3100 docker/smoke_test.sh
```

Builds and starts the stack under its own compose project (`predictai-smoke`), seeds it,
waits for the simulator to score all 24 machines, checks `/ready`, the planner, analytics
and the dashboard, then removes only its own containers and volume. CI runs it on every
push.
