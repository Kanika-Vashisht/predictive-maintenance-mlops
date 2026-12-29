"""Target and feature engineering.

Everything here works per engine (grouped by `unit`) so that one engine's
history never leaks into another engine's features.
"""

import pandas as pd

from predictive_maintenance_mlops.config import RUL_CAP, USED_SENSORS, WINDOW


def add_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Add the remaining-useful-life target to a run-to-failure (train) frame.

    In the training files every engine runs until it fails, so the RUL at a
    given cycle is simply the last cycle of that engine minus the current one.
    With `cap` set, values above it are clipped (piecewise linear target).
    """
    out = df.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = last_cycle - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def build_features(
    df: pd.DataFrame,
    sensors: list[str] = USED_SENSORS,
    window: int = WINDOW,
) -> pd.DataFrame:
    """Raw sensor values plus rolling mean / std over the last `window` cycles.

    Rolling stats only look backwards, so a row never uses future readings.
    """
    out = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    grouped = out.groupby("unit")[sensors]

    rolling_mean = grouped.rolling(window, min_periods=1).mean()
    rolling_std = grouped.rolling(window, min_periods=1).std().fillna(0.0)

    rolling_mean = rolling_mean.reset_index(level=0, drop=True)
    rolling_std = rolling_std.reset_index(level=0, drop=True)

    for col in sensors:
        out[f"{col}_mean{window}"] = rolling_mean[col]
        out[f"{col}_std{window}"] = rolling_std[col]
    return out


def feature_columns(
    sensors: list[str] = USED_SENSORS, window: int = WINDOW
) -> list[str]:
    cols = ["cycle", *sensors]
    for col in sensors:
        cols += [f"{col}_mean{window}", f"{col}_std{window}"]
    return cols


def last_cycle_per_unit(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the most recent row of each engine (how the test set is scored)."""
    idx = df.groupby("unit")["cycle"].idxmax()
    return df.loc[idx].sort_values("unit").reset_index(drop=True)
