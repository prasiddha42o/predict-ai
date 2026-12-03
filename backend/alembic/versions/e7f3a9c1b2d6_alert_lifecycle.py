"""alert lifecycle: acknowledged_at, resolved_at, clear_streak

Revision ID: e7f3a9c1b2d6
Revises: d5e2b7c9a410
Create Date: 2026-12-04 15:00:00

Alerts used to have one flag: acknowledged. Acknowledging closed the episode,
so an alert a technician had already seen re-fired on the next reading, and
an alert nobody acknowledged stayed "active" forever even after the machine
recovered. Now an alert is open until its condition clears (`resolved_at`),
and acknowledging only records that someone is on it.

Existing data: an acknowledged alert was a closed episode under the old rules,
so it is marked resolved at its own timestamp. Unacknowledged alerts stay open
and resolve themselves once their machine reads clear.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "e7f3a9c1b2d6"
down_revision: Union[str, Sequence[str], None] = "d5e2b7c9a410"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("alerts", sa.Column("acknowledged_at", sa.DateTime(), nullable=True))
    op.add_column("alerts", sa.Column("resolved_at", sa.DateTime(), nullable=True))
    op.add_column(
        "alerts",
        sa.Column("clear_streak", sa.Integer(), nullable=False, server_default="0"),
    )
    op.execute(
        "UPDATE alerts SET acknowledged_at = ts, resolved_at = ts WHERE acknowledged"
    )
    op.drop_index("ix_alerts_machine_id_kind_acknowledged", table_name="alerts")
    op.create_index(
        "ix_alerts_machine_id_resolved_at", "alerts", ["machine_id", "resolved_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_alerts_machine_id_resolved_at", table_name="alerts")
    op.create_index(
        "ix_alerts_machine_id_kind_acknowledged",
        "alerts",
        ["machine_id", "kind", "acknowledged"],
    )
    # Under the old rules a resolved alert is a closed episode: acknowledged.
    op.execute("UPDATE alerts SET acknowledged = true WHERE resolved_at IS NOT NULL")
    op.drop_column("alerts", "clear_streak")
    op.drop_column("alerts", "resolved_at")
    op.drop_column("alerts", "acknowledged_at")
