import pandas as pd

from predictive_maintenance_mlops.data import load_cmapss
from predictive_maintenance_mlops.features import (
    add_rul,
    build_features,
    feature_columns,
    last_cycle_per_unit,
)
from predictive_maintenance_mlops.split import split_by_unit


def test_rul_is_zero_at_failure_and_capped(data_dir):
    df = add_rul(load_cmapss("FD001", "train", data_dir), cap=50)
    last_rows = last_cycle_per_unit(df)
    assert (last_rows["rul"] == 0).all()
    assert df["rul"].max() == 50


def test_rul_without_cap_counts_down(data_dir):
    df = add_rul(load_cmapss("FD001", "train", data_dir), cap=None)
    unit1 = df[df["unit"] == 1]
    assert unit1["rul"].iloc[0] == len(unit1) - 1


def test_rolling_features_do_not_mix_engines():
    df = pd.DataFrame(
        {
            "unit": [1, 1, 2, 2],
            "cycle": [1, 2, 1, 2],
            "sensor_2": [10.0, 20.0, 1000.0, 2000.0],
        }
    )
    out = build_features(df, sensors=["sensor_2"], window=5)
    # First row of engine 2 must only see engine 2's first reading.
    assert out.loc[2, "sensor_2_mean5"] == 1000.0
    assert out.loc[1, "sensor_2_mean5"] == 15.0


def test_rolling_features_only_look_back():
    df = pd.DataFrame(
        {"unit": [1] * 3, "cycle": [1, 2, 3], "sensor_2": [1.0, 2.0, 100.0]}
    )
    out = build_features(df, sensors=["sensor_2"], window=2)
    assert out.loc[1, "sensor_2_mean2"] == 1.5  # cycle 3 is not used yet


def test_feature_columns_exist(data_dir):
    out = build_features(load_cmapss("FD001", "train", data_dir))
    assert set(feature_columns()) <= set(out.columns)


def test_split_has_no_engine_in_both_sets(data_dir):
    df = load_cmapss("FD001", "train", data_dir)
    fit, val = split_by_unit(df, val_size=0.3)
    assert set(fit["unit"]).isdisjoint(val["unit"])
    assert len(fit) + len(val) == len(df)
