"""C-MAPSS targets, engine-level split, sequence windows and the NASA score."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ml import cmapss as C


def _units(lengths: dict[int, int]) -> pd.DataFrame:
    rows = [{"unit": u, "cycle": c, "x": float(c)} for u, n in lengths.items()
            for c in range(1, n + 1)]
    return pd.DataFrame(rows)


def test_train_rul_counts_down_to_zero_and_is_capped():
    df = C.add_train_rul(_units({1: 200, 2: 50}))
    one = df[df["unit"] == 1].set_index("cycle")["rul"]
    assert one[200] == 0 and one[150] == 50
    assert one.max() == C.RUL_CAP  # 199 cycles left, capped at 125
    assert C.add_train_rul(_units({1: 200}), cap=None)["rul"].max() == 199


def test_test_rul_adds_the_truth_after_truncation():
    df = C.add_test_rul(_units({1: 10, 2: 5}), rul_truth=[7, 100], cap=None)
    assert df[(df.unit == 1) & (df.cycle == 10)]["rul"].item() == 7
    assert df[(df.unit == 1) & (df.cycle == 1)]["rul"].item() == 16
    assert df[(df.unit == 2) & (df.cycle == 5)]["rul"].item() == 100
    with pytest.raises(ValueError):  # one truth value per engine, no more, no less
        C.add_test_rul(_units({1: 10, 2: 5}), rul_truth=[7])


def test_split_is_by_engine_and_deterministic():
    df = _units({u: 3 for u in range(1, 101)})
    train, val = C.split_units(df, val_fraction=0.2, seed=42)
    assert len(train) == 80 and len(val) == 20
    assert not set(train) & set(val) and set(train) | set(val) == set(range(1, 101))
    assert (train, val) == C.split_units(df, val_fraction=0.2, seed=42)


def test_saved_fd001_split_matches_the_function():
    import json

    from ml.paths import DATA_PROCESSED

    saved = json.loads((DATA_PROCESSED / "cmapss_fd001_split.json").read_text())
    train, _, _ = C.load_subset("FD001")
    assert C.split_units(train, val_fraction=0.2, seed=C.RANDOM_SEED) == (
        saved["train_units"], saved["val_units"])


def test_windows_end_on_their_target_cycle_and_skip_short_engines():
    df = C.add_train_rul(_units({1: 6, 2: 2}), cap=None)
    X, y, units = C.make_sequences(df, ["x"], window=3)
    assert X.shape == (4, 3, 1)  # engine 1: windows ending at cycles 3..6; engine 2 too short
    assert list(units) == [1, 1, 1, 1]
    assert X[0, :, 0].tolist() == [1.0, 2.0, 3.0] and y[0] == 3  # 6 - 3 cycles left
    assert y[-1] == 0


def test_last_window_front_pads_short_engines():
    df = C.add_train_rul(_units({1: 2}), cap=None)
    X, y, _ = C.last_window_per_unit(df, ["x"], window=4)
    assert X[0, :, 0].tolist() == [1.0, 1.0, 1.0, 2.0] and y[0] == 0


def test_nasa_score_penalises_late_harder_than_early():
    assert C.nasa_score([50], [50]) == 0
    late, early = C.nasa_score([50], [60]), C.nasa_score([50], [40])
    assert late == pytest.approx(math.exp(1) - 1)  # d=+10 -> e^(10/10) - 1
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late > early


def test_regression_metrics_by_hand():
    m = C.regression_metrics([10, 20, 30], [12, 18, 30])
    assert m["mae"] == pytest.approx(4 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(8 / 3))
    assert m["bias"] == pytest.approx(0) and m["late_fraction"] == pytest.approx(1 / 3)


def test_metrics_by_stage_buckets_on_true_rul():
    rows = C.metrics_by_stage(np.array([5, 15, 30, 80]), np.array([5, 15, 30, 80]))
    assert [r["n"] for r in rows] == [2, 1, 1] and all(r["mae"] == 0 for r in rows)


def test_fd001_constant_columns():
    train, _, _ = C.load_subset("FD001")
    constant = set(C.constant_sensors(train))
    assert {"op_setting_3", "sensor_1", "sensor_10", "sensor_18", "sensor_19"} <= constant
    assert "sensor_11" not in constant
