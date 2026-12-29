"""Train / validation split by engine.

Rows from the same engine are strongly correlated (cycle 100 looks almost like
cycle 101). A random row split would put neighbouring cycles of the same engine
into both sets and the validation score would look much better than it really
is. So we split on whole engines.
"""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from predictive_maintenance_mlops.config import RANDOM_STATE


def split_by_unit(
    df: pd.DataFrame, val_size: float = 0.2, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=val_size, random_state=random_state
    )
    train_idx, val_idx = next(splitter.split(df, groups=df["unit"]))
    return df.iloc[train_idx].copy(), df.iloc[val_idx].copy()
