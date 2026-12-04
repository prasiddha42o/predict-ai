"""Check the Alembic migrations against a real database (CI runs it on PostgreSQL).

    DATABASE_URL=postgresql://... python scripts/check_migrations.py

1. `upgrade head` on an empty database;
2. the result matches the SQLAlchemy models exactly (no autogenerate diff);
3. every migration downgrades cleanly to an empty database, and back up again.

The test suite checks the same on SQLite; PostgreSQL is where enum types and
ALTER TABLE behave differently enough to need their own run.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alembic import command  # noqa: E402
from alembic.autogenerate import compare_metadata  # noqa: E402
from alembic.migration import MigrationContext  # noqa: E402
from sqlalchemy import inspect  # noqa: E402

import app.models  # noqa: E402,F401  (registers tables on Base.metadata)
from app.db import Base, engine  # noqa: E402
from app.migrations import alembic_config  # noqa: E402


def diff() -> list:
    with engine.connect() as conn:
        return compare_metadata(MigrationContext.configure(conn), Base.metadata)


def main() -> int:
    cfg = alembic_config()
    existing = [t for t in inspect(engine).get_table_names() if t != "alembic_version"]
    if existing:
        print(f"refusing to run: database is not empty ({existing})")
        return 2

    command.upgrade(cfg, "head")
    if d := diff():
        print("schema after `upgrade head` differs from the models:")
        for item in d:
            print("  ", item)
        return 1
    command.downgrade(cfg, "base")
    left = [t for t in inspect(engine).get_table_names() if t != "alembic_version"]
    if left:
        print(f"`downgrade base` left tables behind: {left}")
        return 1
    command.upgrade(cfg, "head")
    print(f"migrations OK on {engine.dialect.name}: upgrade, model diff, downgrade, upgrade")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
