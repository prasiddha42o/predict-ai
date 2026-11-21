"""Schema comes from Alembic only; timestamps are UTC-aware; fleet list is one query."""

from __future__ import annotations

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import event, inspect, text

from app.db import Base, engine
from app.migrations import INITIAL_REVISION, alembic_config, upgrade_database


def _wipe() -> None:
    Base.metadata.drop_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS alembic_version"))


def _diff() -> list:
    with engine.connect() as conn:
        return compare_metadata(MigrationContext.configure(conn), Base.metadata)


def _revision() -> str:
    with engine.connect() as conn:
        return conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()


def _head() -> str:
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def test_migrations_build_exactly_the_models_schema():
    _wipe()
    try:
        upgrade_database()
        assert _diff() == []
        assert _revision() == _head()
        upgrade_database()  # idempotent
    finally:
        _wipe()


def test_legacy_create_all_database_is_adopted_and_upgraded():
    """A DB made by the old create_all path: initial tables, no alembic_version."""
    _wipe()
    try:
        command.upgrade(alembic_config(), INITIAL_REVISION)
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE alembic_version"))
            conn.execute(
                text("INSERT INTO machines (name, machine_type, created_at) "
                     "VALUES ('old', 'MILLING', '2026-01-01 00:00:00')")
            )

        upgrade_database()

        assert _revision() == _head()
        assert _diff() == []
        indexes = {i["name"] for i in inspect(engine).get_indexes("alerts")}
        assert "ix_alerts_machine_id_kind_acknowledged" in indexes
        with engine.connect() as conn:  # data survived
            assert conn.execute(text("SELECT name FROM machines")).scalar_one() == "old"
    finally:
        _wipe()


def test_timestamps_are_serialised_as_utc(client):
    mid = client.post(
        "/machines", json={"name": "M", "machine_type": "milling", "quality_type": "L"}
    ).json()["id"]
    pred = client.post(
        f"/machines/{mid}/score",
        json={"air_temp_k": 298.1, "process_temp_k": 308.6, "rotational_speed_rpm": 1551,
              "torque_nm": 42.8, "tool_wear_min": 0},
    ).json()
    machine = client.get(f"/machines/{mid}").json()
    summary = client.get("/machines").json()[0]
    for ts in (pred["ts"], machine["created_at"], summary["latest_prediction_ts"]):
        assert ts.endswith("+00:00") or ts.endswith("Z"), ts


def test_fleet_list_query_count_does_not_grow_with_fleet_size(client):
    def queries_for_list() -> int:
        count = 0

        def on_execute(*args, **kwargs):
            nonlocal count
            count += 1

        event.listen(engine, "before_cursor_execute", on_execute)
        try:
            assert client.get("/machines").status_code == 200
        finally:
            event.remove(engine, "before_cursor_execute", on_execute)
        return count

    reading = {"air_temp_k": 298.1, "process_temp_k": 308.6, "rotational_speed_rpm": 1551,
               "torque_nm": 42.8, "tool_wear_min": 0}

    def add_machines(n):
        for _ in range(n):
            mid = client.post("/machines", json={"name": "M", "machine_type": "milling",
                                                 "quality_type": "L"}).json()["id"]
            client.post(f"/machines/{mid}/score", json=reading)
            client.post(f"/machines/{mid}/score", json=reading)

    add_machines(2)
    small = queries_for_list()
    add_machines(10)
    assert queries_for_list() == small

    # and each machine still gets its *latest* prediction
    summaries = client.get("/machines").json()
    for s in summaries:
        preds = client.get(f"/machines/{s['id']}/predictions").json()
        assert s["latest_prediction_ts"] == preds[-1]["ts"]
