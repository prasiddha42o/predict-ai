"""add machine_id indexes

Revision ID: d5e2b7c9a410
Revises: c3a1f0d2e7b4
Create Date: 2026-12-04 12:00:00

Every hot query filters by machine: the RUL window and charts ("latest N
readings of machine X"), the fleet list ("latest prediction per machine"),
and alert de-duplication on every scored reading ("open alert of this kind
for machine X"). None of those columns were indexed, so each was a full scan
of a table that grows by one row per machine per simulator tick.
"""
from typing import Sequence, Union

from alembic import op


revision: str = "d5e2b7c9a410"
down_revision: Union[str, Sequence[str], None] = "c3a1f0d2e7b4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "ix_sensor_readings_machine_id_id", "sensor_readings", ["machine_id", "id"]
    )
    op.create_index("ix_predictions_machine_id_id", "predictions", ["machine_id", "id"])
    op.create_index(
        "ix_alerts_machine_id_kind_acknowledged",
        "alerts",
        ["machine_id", "kind", "acknowledged"],
    )
    op.create_index(
        "ix_maintenance_records_machine_id", "maintenance_records", ["machine_id"]
    )


def downgrade() -> None:
    op.drop_index("ix_maintenance_records_machine_id", table_name="maintenance_records")
    op.drop_index("ix_alerts_machine_id_kind_acknowledged", table_name="alerts")
    op.drop_index("ix_predictions_machine_id_id", table_name="predictions")
    op.drop_index("ix_sensor_readings_machine_id_id", table_name="sensor_readings")
