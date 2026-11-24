"""Shared pytest fixtures.

The test suite drops and recreates every table before each test, so it must
never be able to reach a real database. DATABASE_URL is therefore *forced*
(not `setdefault`) to a throwaway SQLite file in a fresh temp directory,
before `app.db` is first imported anywhere (it opens the engine at module
import time). A DATABASE_URL exported in the developer's shell, or set in
`backend/.env`, is deliberately ignored here -- environment variables take
precedence over `.env` in pydantic-settings, so overriding the variable is
enough to beat both.

`_assert_test_database` re-checks the engine's actual URL before any
destructive call, so a future change to how settings load can't silently
point `drop_all` at something real.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

_TEST_DB_DIR = Path(tempfile.mkdtemp(prefix="predictai-tests-"))
TEST_DATABASE_URL = f"sqlite:///{_TEST_DB_DIR / 'test.db'}"
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
# Each test rebuilds the schema itself (drop_all/create_all below) -- far
# faster than replaying migrations per test. test_migrations.py checks that
# the migrations produce the same schema as the models.
os.environ["RUN_MIGRATIONS_ON_STARTUP"] = "false"
# The background simulator must not write to the database while tests run.
os.environ["SIMULATOR_RUN_WITHOUT_CLIENTS"] = "false"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import Base, engine  # noqa: E402
from app.main import app  # noqa: E402


def _assert_test_database() -> None:
    actual = engine.url.render_as_string(hide_password=False)
    if actual != TEST_DATABASE_URL:
        raise RuntimeError(
            f"Refusing to drop tables: engine points at {actual!r}, "
            f"not the isolated test database {TEST_DATABASE_URL!r}."
        )


def pytest_sessionfinish(session, exitstatus) -> None:
    engine.dispose()
    shutil.rmtree(_TEST_DB_DIR, ignore_errors=True)


@pytest.fixture()
def client():
    _assert_test_database()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as c:
        yield c
