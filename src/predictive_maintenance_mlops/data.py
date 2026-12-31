"""Loading the NASA C-MAPSS turbofan files."""

from pathlib import Path

import pandas as pd

from predictive_maintenance_mlops.config import ALL_COLS, DATA_DIR

SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def _subset_dir(subset: str, data_dir: Path) -> Path:
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}, expected one of {SUBSETS}")
    return data_dir / subset


def load_cmapss(subset: str, split: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the train or test file of one subset with named columns.

    The raw files are space separated with no header, and every line ends with
    two trailing spaces. Reading them with sep=" " gives two extra empty
    columns, so we split on any whitespace instead and check the width.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    path = _subset_dir(subset, data_dir) / f"{split}_{subset}.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None)

    if df.shape[1] != len(ALL_COLS):
        raise ValueError(
            f"{path.name}: expected {len(ALL_COLS)} columns, got {df.shape[1]}"
        )

    df.columns = ALL_COLS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df


def stack_engines(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Join engines from several files. Every file numbers its engines from 1,
    so they are renumbered to keep two different engines from being merged."""
    out, offset = [], 0
    for df in frames:
        out.append(df.assign(unit=df["unit"] + offset))
        offset += int(df["unit"].max())
    return pd.concat(out, ignore_index=True)


def load_test_rul(subset: str, data_dir: Path = DATA_DIR) -> pd.Series:
    """True RUL at the last recorded cycle of each test engine, indexed by unit."""
    path = _subset_dir(subset, data_dir) / f"RUL_{subset}.txt"
    rul = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0]
    rul.index = pd.RangeIndex(1, len(rul) + 1, name="unit")
    rul.name = "rul"
    return rul.astype(int)
