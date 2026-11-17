"""add UNKNOWN health status

Revision ID: c3a1f0d2e7b4
Revises: b86339102b96
Create Date: 2026-12-04 10:00:00

A turbofan engine with fewer cycles than the RUL model's window used to be
stored as NORMAL. It is now UNKNOWN ("insufficient data"), which needs a new
value on the `healthstatus` enum.

Only PostgreSQL has a native enum type to alter. SQLite stores the enum as a
plain VARCHAR with no CHECK constraint (SQLAlchemy's default), so there is
nothing to change there.
"""
from typing import Sequence, Union

from alembic import op


revision: str = "c3a1f0d2e7b4"
down_revision: Union[str, Sequence[str], None] = "b86339102b96"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        # ADD VALUE cannot be used in the same transaction that adds it, and
        # older PostgreSQL versions refuse it inside any transaction block.
        with op.get_context().autocommit_block():
            op.execute("ALTER TYPE healthstatus ADD VALUE IF NOT EXISTS 'UNKNOWN'")


def downgrade() -> None:
    # PostgreSQL cannot drop a value from an enum. Rows that use it are mapped
    # back to the closest old meaning; the type keeps the unused value.
    op.execute("UPDATE predictions SET status = 'NORMAL' WHERE status = 'UNKNOWN'")
