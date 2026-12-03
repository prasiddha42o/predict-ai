"""Pydantic request/response schemas.

Kept separate from the ORM models (`app/models.py`) on purpose: the API
contract and the storage schema are allowed to drift -- e.g. a reading payload
is a flat dict in the DB but a validated, machine-type-specific shape here.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.models import AlertKind, AlertSeverity, HealthStatus, MachineType

#: Input models reject NaN/Infinity (Python's JSON parser accepts the bare
#: `NaN` token) and unknown fields (a typo'd sensor name must fail loudly,
#: not be silently ignored).
_STRICT_INPUT = ConfigDict(allow_inf_nan=False, extra="forbid")

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ShortName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
QualityType = Annotated[str, StringConstraints(pattern="^[LMH]$")]

#: C-MAPSS sensor channels a turbofan reading must carry -- all 21, exactly.
TURBOFAN_SENSORS = frozenset(f"sensor_{i}" for i in range(1, 22))

# --------------------------------------------------------------------------- #
# Machines
# --------------------------------------------------------------------------- #


class MachineOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    machine_type: MachineType
    quality_type: str | None
    created_at: datetime


class MachineCreate(BaseModel):
    model_config = _STRICT_INPUT

    name: ShortName
    machine_type: MachineType
    #: AI4I quality tier. Required for milling machines (the models use it as
    #: a feature), meaningless for turbofan engines.
    quality_type: QualityType | None = None

    @model_validator(mode="after")
    def _quality_type_matches_machine_type(self) -> "MachineCreate":
        if self.machine_type == MachineType.MILLING and self.quality_type is None:
            raise ValueError("quality_type (L, M or H) is required for milling machines")
        if self.machine_type == MachineType.TURBOFAN and self.quality_type is not None:
            raise ValueError("quality_type only applies to milling machines")
        return self


class MachineSummary(MachineOut):
    """Machine plus its latest known status, for the fleet dashboard list."""

    latest_status: HealthStatus | None = None
    latest_failure_probability: float | None = None
    latest_anomaly_score: float | None = None
    latest_rul_cycles: float | None = None
    latest_prediction_ts: datetime | None = None


# --------------------------------------------------------------------------- #
# Sensor readings
# --------------------------------------------------------------------------- #


class MillingReadingIn(BaseModel):
    """Raw AI4I-style sensor payload -- same fields `ml.data.SENSOR_COLS` expects.

    Bounds are *physical plausibility* limits, deliberately much wider than
    the AI4I training range: an out-of-distribution but real reading should
    still be scored (and will likely trip the anomaly detectors), while a
    sensor glitch like -1e9 K is rejected instead of being turned into a
    confident-looking prediction.

    `type` is optional: the machine's own quality tier is used when omitted,
    and a reading that contradicts it is rejected.
    """

    model_config = _STRICT_INPUT

    air_temp_k: float = Field(ge=200, le=500)
    process_temp_k: float = Field(ge=200, le=500)
    rotational_speed_rpm: float = Field(ge=0, le=10_000)
    torque_nm: float = Field(ge=0, le=500)
    tool_wear_min: float = Field(ge=0, le=1_000)
    type: QualityType | None = None


class TurbofanReadingIn(BaseModel):
    """One C-MAPSS cycle: 21 sensors + 3 operating settings, before dropping constants.

    All 21 sensors are required and nothing else is accepted. A reading
    missing a channel used to be stored anyway, and then broke scoring for
    every following cycle while it sat inside the model's 30-cycle window.
    """

    model_config = _STRICT_INPUT

    cycle: int = Field(ge=1)
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensors: dict[str, float] = Field(description="sensor_1..sensor_21 -> value")

    @model_validator(mode="after")
    def _all_sensors_exactly(self) -> "TurbofanReadingIn":
        keys = set(self.sensors)
        missing = sorted(TURBOFAN_SENSORS - keys, key=lambda k: int(k.split("_")[1]))
        unknown = sorted(keys - TURBOFAN_SENSORS)
        if missing or unknown:
            parts = []
            if missing:
                parts.append(f"missing {', '.join(missing)}")
            if unknown:
                parts.append(f"unknown {', '.join(unknown)}")
            raise ValueError(f"sensors must be exactly sensor_1..sensor_21: {'; '.join(parts)}")
        return self


class ReadingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: int
    ts: datetime
    cycle: int | None
    payload: dict


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: int
    ts: datetime
    failure_probability: float | None
    anomaly_score: float | None
    rul_cycles: float | None
    status: HealthStatus
    explanation: dict | None


# --------------------------------------------------------------------------- #
# Alerts
# --------------------------------------------------------------------------- #


AlertState = Literal["active", "acknowledged", "resolved"]


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: int
    #: So the dashboard can say *which* machine an alert is about.
    machine_name: str
    ts: datetime
    severity: AlertSeverity
    kind: AlertKind
    message: str
    recommended_action: str
    acknowledged: bool
    acknowledged_at: datetime | None
    resolved_at: datetime | None
    #: active | acknowledged | resolved -- see app/alerts.py.
    state: AlertState


# --------------------------------------------------------------------------- #
# Maintenance history
# --------------------------------------------------------------------------- #


class MaintenanceRecordIn(BaseModel):
    model_config = _STRICT_INPUT

    machine_id: int
    maintenance_date: date
    issue: NonEmptyStr
    action_taken: NonEmptyStr
    parts_replaced: str | None = None
    technician: ShortName
    cost: float = Field(ge=0)


class MaintenanceRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_id: int
    maintenance_date: date
    issue: str
    action_taken: str
    parts_replaced: str | None
    technician: str
    cost: float
    created_at: datetime
