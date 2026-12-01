"""Sensor simulator -- section 18 of the PRD ("Sensor Simulator").

Milling machines: AI4I has no per-machine trajectories (see the root README's
"Scope change" note -- each row is an independent snapshot), so a machine's
*baseline* is a replay of real AI4I rows that did not fail, in their original
order: ambient and process temperatures then drift slowly the way the dataset
does, and speed/torque keep their real joint distribution. Each machine
starts at its own point in that sequence. On top of the baseline:

* the machine's own tool wears and is replaced before AI4I's 200-240 min
  tool-wear failure window, as a maintained machine's would be;
* occasionally an "episode" ramps the readings toward one of the three
  *deterministic* failure modes notebook 02 reconstructed (overstrain, heat
  dissipation, power), then resets ("repaired"), like the PRD's
  72C -> 76C -> 81C -> 85C escalation example.

An earlier version synthesised the baseline from hand-picked constants
(298 K air, 1500 rpm...). Measured against the training data its population
stability index was 1.4-4.4 on most sensors -- far outside anything the
models were trained on, which the drift monitor (app/routers/monitoring.py)
would rightly have flagged permanently. Replaying real rows brings every
sensor under 0.12 except tool wear, which differs by design (tools are
replaced earlier than in AI4I's data).

Calibrated against the production models (18 machines x 1,500 ticks): ~89%
of readings normal, ~6% critical, ~5% warning. About 1% of readings are
critical with no episode at all: that is the classifier's own false-alarm
rate at its cost-optimised threshold, not a simulator artefact.

Turbofan engines: replays real NASA C-MAPSS FD001 *run-to-failure*
trajectories cycle by cycle. They come from the 20 training engines that
notebook 07 held out for validation (the same engine-level split, recomputed
here deterministically) -- the LSTM never fit on them, and unlike the test
set, which stops at a random point before failure, they run all the way to
the end of life, so the dashboard actually sees engines degrade and fail.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ml import cmapss as C
from ml import data as D

# --- milling -------------------------------------------------------------- #

#: Chance per tick that a healthy machine starts drifting toward a failure.
_EPISODE_START_PROB = 0.004
#: Ticks for an episode to ramp from normal to its full failure signature.
_EPISODE_RAMP_TICKS = 20
#: Chance per tick, once fully developed, that the fault is repaired.
_EPISODE_RESET_PROB = 0.25
#: Tools are replaced at a random wear in this band -- before AI4I's
#: 200-240 min tool-wear failure window, as a maintained machine would be.
_TOOL_REPLACE_MIN = (170.0, 200.0)

_EPISODE_MODES = ("overstrain", "heat_dissipation", "power")
_BASELINE_COLS = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm"]


@lru_cache(maxsize=1)
def _baseline_rows() -> np.ndarray:
    """AI4I rows with no failure, in dataset (UDI) order: the healthy baseline."""
    df = D.load_raw()
    healthy = df[df[D.TARGET] == 0].sort_values("udi")
    return healthy[_BASELINE_COLS].to_numpy(dtype=float)


@dataclass
class MillingSimState:
    """Per-machine generator. One instance per milling machine, held for the
    process lifetime so successive `tick()` calls form a trajectory.
    """

    quality_type: str = "M"
    seed: int = 0
    tool_wear_min: float = field(default=0.0, init=False)
    tool_limit_min: float = field(default=0.0, init=False)
    episode_mode: str = field(default="none", init=False)
    episode_tick: int = field(default=0, init=False)
    _cursor: int = field(default=0, init=False, repr=False)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._cursor = self._rng.randrange(len(_baseline_rows()))
        # Machines start part-way through a tool's life, not all at zero.
        self.tool_wear_min = self._rng.uniform(0, 150)
        self.tool_limit_min = self._rng.uniform(*_TOOL_REPLACE_MIN)

    def tick(self) -> dict:
        rng = self._rng
        rows = _baseline_rows()
        air, process, rpm, torque = rows[self._cursor]
        self._cursor = (self._cursor + 1) % len(rows)

        if self.episode_mode == "none" and rng.random() < _EPISODE_START_PROB:
            self.episode_mode = rng.choice(_EPISODE_MODES)
            self.episode_tick = 0

        self.tool_wear_min += rng.uniform(0.5, 2.0)
        if self.tool_wear_min >= self.tool_limit_min:
            self.tool_wear_min = 0.0  # tool replaced
            self.tool_limit_min = rng.uniform(*_TOOL_REPLACE_MIN)

        if self.episode_mode != "none":
            self.episode_tick += 1
            progress = min(self.episode_tick / _EPISODE_RAMP_TICKS, 1.0)
            if self.episode_mode == "overstrain":
                # Overstrain is wear x torque: rising load on a worn tool.
                torque += progress * 30
                if progress > 0.5:
                    self.tool_wear_min = max(self.tool_wear_min, 150.0)
            elif self.episode_mode == "heat_dissipation":
                # Cooling degrades: process-air gap closes toward 7 K while
                # the spindle slows toward 1300 rpm.
                process -= progress * (process - air - 7.0)
                rpm -= progress * max(rpm - 1300.0, 0.0)
            elif self.episode_mode == "power":
                torque += progress * 25
                rpm += progress * 450
            if progress >= 1.0 and rng.random() < _EPISODE_RESET_PROB:
                self.episode_mode = "none"

        return {
            "air_temp_k": round(float(air), 2),
            "process_temp_k": round(float(process), 2),
            "rotational_speed_rpm": round(float(rpm), 1),
            "torque_nm": round(max(float(torque), 3.0), 2),
            "tool_wear_min": round(self.tool_wear_min, 1),
            "type": self.quality_type,
        }


# --- turbofan ------------------------------------------------------------- #


@lru_cache(maxsize=1)
def replay_units() -> tuple[int, ...]:
    """FD001 training engines held out for validation in notebook 07."""
    train, _, _ = C.load_subset("FD001")
    _, val_units = C.split_units(train, val_fraction=0.2, seed=C.RANDOM_SEED)
    return tuple(val_units)


@lru_cache(maxsize=None)
def _trajectory(unit: int) -> tuple[dict, ...]:
    train, _, _ = C.load_subset("FD001")
    g = train[train["unit"] == unit].sort_values("cycle")
    if g.empty:
        raise ValueError(f"no C-MAPSS FD001 training engine with unit={unit}")
    return tuple(g.to_dict("records"))


def life_cycles(unit: int) -> int:
    """Total cycles from new to failure for one replay engine."""
    return len(_trajectory(unit))


@dataclass
class TurbofanSimState:
    """Replays one real run-to-failure FD001 engine, cycle by cycle.

    When the engine reaches its last cycle (failure), it is "replaced": the
    replay starts again at cycle 1, which the scoring path recognises as a new
    run. `start_cycle` resumes a replay where a previous process left off.
    """

    unit: int
    start_cycle: int = 0
    _cursor: int = field(default=0, init=False)
    _trajectory: tuple[dict, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        self._trajectory = _trajectory(self.unit)
        # start_cycle is the last cycle already recorded; continue after it.
        self._cursor = self.start_cycle % len(self._trajectory)

    def tick(self) -> dict:
        row = self._trajectory[self._cursor]
        self._cursor = (self._cursor + 1) % len(self._trajectory)
        return {
            "cycle": int(row["cycle"]),
            "op_setting_1": row["op_setting_1"],
            "op_setting_2": row["op_setting_2"],
            "op_setting_3": row["op_setting_3"],
            "sensors": {f"sensor_{i}": row[f"sensor_{i}"] for i in range(1, 22)},
        }
