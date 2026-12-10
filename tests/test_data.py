import pytest

from predictive_maintenance_mlops.config import ALL_COLS
from predictive_maintenance_mlops.data import load_cmapss, load_test_rul


def test_train_has_named_columns_and_no_empty_ones(data_dir):
    df = load_cmapss("FD001", "train", data_dir)
    assert list(df.columns) == ALL_COLS
    assert not df.isna().any().any()


def test_cycles_start_at_one_per_unit(data_dir):
    df = load_cmapss("FD001", "train", data_dir)
    assert (df.groupby("unit")["cycle"].min() == 1).all()


def test_rul_file_matches_number_of_test_units(data_dir):
    test = load_cmapss("FD001", "test", data_dir)
    rul = load_test_rul("FD001", data_dir)
    assert len(rul) == test["unit"].nunique()
    assert rul.index.min() == 1


def test_bad_arguments(data_dir):
    with pytest.raises(ValueError):
        load_cmapss("FD009", "train", data_dir)
    with pytest.raises(ValueError):
        load_cmapss("FD001", "validation", data_dir)
