"""The suite must never be able to touch a real database."""

from __future__ import annotations

from tests.conftest import TEST_DATABASE_URL, _assert_test_database


def test_engine_points_at_isolated_temp_database():
    from app.db import engine

    assert engine.url.render_as_string(hide_password=False) == TEST_DATABASE_URL
    assert "predictai-tests-" in TEST_DATABASE_URL
    _assert_test_database()  # does not raise
