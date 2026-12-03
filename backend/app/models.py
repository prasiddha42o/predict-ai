"""SQLAlchemy ORM models.

Two machine types, not one: `MILLING` machines are scored by the AI4I models
(failure probability, anomaly score) from a single sensor snapshot; `TURBOFAN`
engines are scored by the C-MAPSS LSTM (remaining useful life) over a rolling
30-cycle window. These are genuinely different modelling problems -- see the
root README's "Scope change" note -- so a machine's type determines which
readings and predictions apply to it rather than every machine carrying every
field.
"""

from __future__ import annotations

import enum
from datetime import date, datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    """Timezone-aware current time in UTC. The only clock the app uses."""
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Stores UTC as a naive timestamp; always hands back an *aware* UTC datetime.

    Plain `DateTime` round-trips naive datetimes, which serialise to JSON with
    no offset ("2026-12-03T06:47:06"). Browsers parse that as *local* time, so
    every timestamp on the dashboard was off by the viewer's UTC offset. With
    this type the API always emits "+00:00".

    The column stays `TIMESTAMP WITHOUT TIME ZONE` (SQLite has no tz-aware
    type anyway), so existing rows -- written with `datetime.utcnow()`, i.e.
    naive UTC -- are read back correctly and no data migration is needed.
    """

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime: use app.models.utcnow() / an aware datetime")
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc)


class HealthStatus(str, enum.Enum):
    #: Scored, but the model has too little data to judge yet (e.g. a turbofan
    #: engine with fewer cycles than the RUL model's window). Distinct from
    #: NORMAL on purpose: "no evidence yet" is not "healthy".
    UNKNOWN = "unknown"
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertSeverity(str, enum.Enum):
    WARNING = "warning"
    CRITICAL = "critical"


class AlertKind(str, enum.Enum):
    FAILURE_PROBABILITY = "failure_probability"
    ANOMALY_SCORE = "anomaly_score"
    RUL = "rul"


class MachineType(str, enum.Enum):
    MILLING = "milling"
    TURBOFAN = "turbofan"


class Machine(Base):
    __tablename__ = "machines"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    machine_type: Mapped[MachineType] = mapped_column(Enum(MachineType))
    #: AI4I quality variant (L/M/H), only meaningful for milling machines.
    quality_type: Mapped[str | None] = mapped_column(String(1), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    readings: Mapped[list["SensorReading"]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )
    alerts: Mapped[list["Alert"]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )
    maintenance_records: Mapped[list["MaintenanceRecord"]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )


class SensorReading(Base):
    """One sensor snapshot. `payload` shape depends on the machine's type.

    Milling: air_temp_k, process_temp_k, rotational_speed_rpm, torque_nm,
    tool_wear_min. Turbofan: sensor_2..sensor_21 (minus the constant ones) and
    op_setting_1/2, plus `cycle`, the engine's own operating-cycle counter --
    the LSTM's window is defined on cycle order, not wall-clock time.
    """

    __tablename__ = "sensor_readings"
    #: "Latest N readings of machine X" (charts, the RUL window).
    __table_args__ = (Index("ix_sensor_readings_machine_id_id", "machine_id", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id"))
    ts: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    cycle: Mapped[int | None] = mapped_column(nullable=True)
    payload: Mapped[dict] = mapped_column(JSON)

    machine: Mapped[Machine] = relationship(back_populates="readings")


class Prediction(Base):
    """One scored reading. Milling fields and turbofan fields are mutually
    exclusive -- which ones are populated follows from `machine.machine_type`.
    """

    __tablename__ = "predictions"
    #: "Latest prediction(s) of machine X" (fleet list, detail page).
    __table_args__ = (Index("ix_predictions_machine_id_id", "machine_id", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id"))
    reading_id: Mapped[int | None] = mapped_column(
        ForeignKey("sensor_readings.id"), nullable=True
    )
    ts: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)

    # Milling machines
    failure_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Turbofan engines
    rul_cycles: Mapped[float | None] = mapped_column(Float, nullable=True)

    status: Mapped[HealthStatus] = mapped_column(Enum(HealthStatus))
    #: Top contributing signals, e.g. SHAP attribution or per-feature
    #: reconstruction error -- whatever the model that produced this
    #: prediction can explain itself with.
    explanation: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    machine: Mapped[Machine] = relationship(back_populates="predictions")


class Alert(Base):
    __tablename__ = "alerts"
    #: "Unresolved alerts for machine X" -- checked on every scored reading.
    __table_args__ = (
        Index("ix_alerts_machine_id_resolved_at", "machine_id", "resolved_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id"))
    ts: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    severity: Mapped[AlertSeverity] = mapped_column(Enum(AlertSeverity))
    kind: Mapped[AlertKind] = mapped_column(Enum(AlertKind))
    message: Mapped[str] = mapped_column(Text)
    recommended_action: Mapped[str] = mapped_column(Text)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    #: When a person acknowledged it ("I'm on it"). Acknowledging does not
    #: close the alert -- the condition clearing does (`resolved_at`).
    acknowledged_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    #: When the condition cleared and the alert closed itself (app/alerts.py).
    #: NULL while the alert is open.
    resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    #: Consecutive readings since the condition was last seen; the alert
    #: resolves when this reaches `alerts.RESOLVE_AFTER_CLEAR_READINGS`.
    clear_streak: Mapped[int] = mapped_column(Integer, default=0, server_default="0")

    machine: Mapped[Machine] = relationship(back_populates="alerts")

    @property
    def machine_name(self) -> str:
        return self.machine.name

    @property
    def state(self) -> str:
        """active (open, nobody on it), acknowledged (open, someone on it) or resolved."""
        if self.resolved_at is not None:
            return "resolved"
        return "acknowledged" if self.acknowledged else "active"


class MaintenanceRecord(Base):
    """Manually logged maintenance history -- section 20 of the PRD.

    Kept independent of predictions/alerts: a technician records what was
    actually done, which is ground truth that the model's alerts can later be
    checked against ("machines with frequent vibration anomalies need
    maintenance roughly every X operating hours").
    """

    __tablename__ = "maintenance_records"
    __table_args__ = (Index("ix_maintenance_records_machine_id", "machine_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id"))
    maintenance_date: Mapped[date] = mapped_column(Date)
    issue: Mapped[str] = mapped_column(Text)
    action_taken: Mapped[str] = mapped_column(Text)
    parts_replaced: Mapped[str | None] = mapped_column(Text, nullable=True)
    technician: Mapped[str] = mapped_column(String(120))
    cost: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    machine: Mapped[Machine] = relationship(back_populates="maintenance_records")
