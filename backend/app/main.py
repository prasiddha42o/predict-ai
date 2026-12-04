"""PredictAI inference API -- FastAPI app factory."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app import ws
from app.config import get_settings
from app.db import engine
from app.migrations import upgrade_database
from app.ml.registry import get_registry
from app.routers import (
    alerts,
    analytics,
    machines,
    maintenance,
    monitoring,
    planning,
    predictions,
    whatif,
)
from app.ws import router as ws_router
from app.ws import simulator_loop

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Alembic is the only schema path (see app/migrations.py). Idempotent:
    # a no-op when the database is already at head.
    if settings.run_migrations_on_startup:
        upgrade_database()
    task = asyncio.create_task(simulator_loop())
    app.state.simulator_task = task
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(
    title="PredictAI",
    description="Predictive maintenance & machine health inference API.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # The alert history page pages with it (app/routers/alerts.py).
    expose_headers=["X-Total-Count"],
)

app.include_router(machines.router)
app.include_router(predictions.router)
app.include_router(alerts.router)
app.include_router(maintenance.router)
app.include_router(monitoring.router)
app.include_router(planning.router)
app.include_router(analytics.router)
app.include_router(whatif.router)
app.include_router(ws_router)


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Liveness: the process is up and serving requests. Checks nothing else."""
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready() -> JSONResponse:
    """Readiness: everything the API needs to do useful work.

    503 if the database is unreachable, the models fail to load, or the
    simulator task has died -- the conditions under which /health alone would
    still cheerfully report "ok".
    """
    checks: dict[str, str] = {}

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # noqa: BLE001
        checks["database"] = f"error: {type(exc).__name__}"

    try:
        get_registry()
        checks["models"] = "ok"
    except Exception as exc:  # noqa: BLE001
        checks["models"] = f"error: {type(exc).__name__}"

    task = getattr(app.state, "simulator_task", None)
    checks["simulator"] = "ok" if task is not None and not task.done() else "stopped"

    healthy = all(v == "ok" for v in checks.values())
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": "ok" if healthy else "degraded",
            "checks": checks,
            "simulator_last_tick_at": ws.last_tick_at.isoformat() if ws.last_tick_at else None,
        },
    )
