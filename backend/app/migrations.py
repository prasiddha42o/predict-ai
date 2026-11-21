"""Alembic is the only thing that creates or changes the schema.

The app used to call `Base.metadata.create_all()` at startup and in the seed
script. That built tables Alembic didn't know about, so a later
`alembic upgrade head` tried to create them again and failed -- and any
schema change after the first one never reached a database that was created
that way. Now startup, the seed script and `alembic upgrade head` all run the
same migrations.

Databases created by the old `create_all` path (tables present, no
`alembic_version` table) are adopted: stamped at the initial revision, whose
schema is exactly what `create_all` produced back then, and then upgraded
normally.
"""

from __future__ import annotations

import logging

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from app.config import BACKEND_DIR
from app.db import engine

logger = logging.getLogger(__name__)

#: The revision a pre-Alembic `create_all` database corresponds to.
INITIAL_REVISION = "b86339102b96"


def alembic_config() -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    # Don't let alembic.ini's logging config replace the running app's.
    cfg.attributes["configure_logger"] = False
    return cfg


def upgrade_database() -> None:
    """Bring the database to the latest revision, adopting legacy databases."""
    cfg = alembic_config()
    tables = set(inspect(engine).get_table_names())
    if "machines" in tables and "alembic_version" not in tables:
        logger.warning(
            "database has tables but no alembic_version (created by the old "
            "create_all path); stamping at %s before upgrading",
            INITIAL_REVISION,
        )
        command.stamp(cfg, INITIAL_REVISION)
    command.upgrade(cfg, "head")
