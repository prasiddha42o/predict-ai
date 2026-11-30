"""Grouped SHAP explanations follow explainability.json's presentation rules."""

from __future__ import annotations

import pytest

from app.alerts import _failure_recommended_action
from app.ml.inference_milling import LOW_SIGNAL_LOG_ODDS, score_milling_reading
from app.ml.registry import get_registry

REG = get_registry()
GROUPS = REG.failure_classifier.explainability["feature_groups"]

NORMAL = {"air_temp_k": 298.1, "process_temp_k": 308.6, "rotational_speed_rpm": 1551,
          "torque_nm": 42.8, "tool_wear_min": 0, "type": "M"}
OVERSTRAIN = {"air_temp_k": 302.5, "process_temp_k": 312.0, "rotational_speed_rpm": 1350,
              "torque_nm": 62.0, "tool_wear_min": 220, "type": "L"}
# Heat dissipation: process - air < 8.6 K and speed < 1380 rpm (notebook 02).
HEAT = {"air_temp_k": 302.0, "process_temp_k": 309.5, "rotational_speed_rpm": 1300,
        "torque_nm": 50.0, "tool_wear_min": 50, "type": "L"}
# Power: torque x speed above 9000 W.
POWER = {"air_temp_k": 298.0, "process_temp_k": 308.5, "rotational_speed_rpm": 2000,
         "torque_nm": 65.0, "tool_wear_min": 50, "type": "M"}


def _explain(reading):
    return score_milling_reading(reading, REG)["explanation"]


def test_every_model_feature_belongs_to_exactly_one_group():
    grouped = [f for fs in GROUPS.values() for f in fs]
    assert sorted(grouped) == sorted(REG.failure_classifier.features)


@pytest.mark.parametrize("reading", [NORMAL, OVERSTRAIN, HEAT, POWER])
def test_group_attribution_adds_up(reading):
    exp = _explain(reading)
    groups = exp["driver_groups"]
    # SHAP is additive: the groups carry exactly the per-feature total.
    assert len(groups) == len(GROUPS)
    shares = sum(abs(g["pct"]) for g in groups)
    assert shares == pytest.approx(100, abs=0.5)
    assert abs(groups[0]["shap_value"]) == pytest.approx(exp["max_group_log_odds"])


def test_normal_reading_has_no_strong_signal():
    exp = _explain(NORMAL)
    assert exp["signal_strength"] == "weak"
    assert exp["max_group_log_odds"] < LOW_SIGNAL_LOG_ODDS


@pytest.mark.parametrize(
    "reading, group, action_word",
    [
        (OVERSTRAIN, "wear (wear x torque)", "tool wear"),
        (HEAT, "thermal", "cooling"),
        (POWER, "power (torque x speed)", "drive power"),
    ],
)
def test_failure_modes_are_attributed_to_their_physical_group(reading, group, action_word):
    result = score_milling_reading(reading, REG)
    exp = result["explanation"]
    assert result["status"] == "critical"
    assert exp["signal_strength"] == "strong"
    assert exp["driver_groups"][0]["group"] == group
    assert exp["driver_groups"][0]["shap_value"] > 0
    assert action_word in _failure_recommended_action(exp)
