"""AI4I schema, feature engineering, the frozen split and the shared feature matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import data as D
from ml.preprocessing.tabular import to_model_matrix

ROW = pd.DataFrame([{
    "air_temp_k": 300.0, "process_temp_k": 310.5, "rotational_speed_rpm": 1500.0,
    "torque_nm": 40.0, "tool_wear_min": 100.0, "type": "M",
}])


@pytest.fixture(scope="module")
def raw():
    return D.load_raw()


def test_raw_schema_and_class_balance(raw):
    assert len(raw) == 10_000
    assert int(raw[D.TARGET].sum()) == 339
    assert set(D.SENSOR_COLS + ["udi", "type", D.TARGET]) <= set(raw.columns)
    assert raw["udi"].is_unique


def test_engineered_features_match_their_physics():
    out = D.engineer_features(ROW)
    row = out.iloc[0]
    assert row["temp_diff_k"] == pytest.approx(10.5)
    assert row["power_w"] == pytest.approx(40.0 * 1500.0 * 2 * np.pi / 60)  # ~6283 W
    assert row["wear_torque"] == pytest.approx(4000.0)
    assert row["type_ordinal"] == 1
    assert "power_w" not in ROW.columns  # pure: the input is untouched


def test_frozen_split_is_disjoint_complete_and_stratified(raw):
    split = D.load_split()
    parts = {k: set(split[k]) for k in ("train", "val", "test")}
    assert [len(parts[k]) for k in ("train", "val", "test")] == [6000, 2000, 2000]
    assert not (parts["train"] & parts["val"] or parts["train"] & parts["test"]
                or parts["val"] & parts["test"])
    assert parts["train"] | parts["val"] | parts["test"] == set(raw["udi"])

    overall = raw[D.TARGET].mean()
    for part in D.apply_split(raw, split):
        assert part[D.TARGET].mean() == pytest.approx(overall, abs=0.002)


def test_split_is_reproducible_from_its_seed(raw):
    """Re-deriving the split gives exactly the frozen one every model was scored on."""
    again = D.make_split(raw, seed=split_seed(), save=False)
    frozen = D.load_split()
    assert all(again[k] == frozen[k] for k in ("train", "val", "test"))


def split_seed() -> int:
    return int(D.load_split().get("seed", D.RANDOM_SEED))


def test_model_matrix_pins_column_order_and_encodes_type():
    features = ["type", "wear_torque", "air_temp_k", "power_w"]
    X = to_model_matrix(ROW, features)
    assert list(X.columns) == features  # order is the contract with the saved model
    assert X["type"].iloc[0] == D.TYPE_ORDER["M"]
    assert X["wear_torque"].iloc[0] == pytest.approx(4000.0)


def test_model_matrix_matches_saved_feature_config():
    import json

    from ml.paths import MODELS

    config = json.loads((MODELS / "failure_classifier" / "feature_config.json").read_text())
    X = to_model_matrix(ROW, config["features"])
    assert list(X.columns) == config["features"]
    assert config["type_encoding"] == D.TYPE_ORDER
    assert not X.isna().any().any()
