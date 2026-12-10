"""Paths and constants shared across the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

ID_COLS = ["unit", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = ID_COLS + SETTING_COLS + SENSOR_COLS

# In FD001 these sensors are flat or close to flat for the whole life of every
# engine (see notebooks/01_eda_fd001.ipynb), so they carry no signal about wear.
# sensor_6 technically changes but only between two values for a few rows.
DROPPED_SENSORS = [f"sensor_{i}" for i in (1, 5, 6, 10, 16, 18, 19)]
USED_SENSORS = [c for c in SENSOR_COLS if c not in DROPPED_SENSORS]

# Engines look healthy for a long time before they start degrading, so a plain
# countdown from the first cycle is not realistic. We cap the target instead.
RUL_CAP = 125

# Rolling window (in cycles) for the smoothed sensor features. Tried 10, 20 and
# 30; 30 gave the lowest validation RMSE for both tree models.
WINDOW = 30

RANDOM_STATE = 42
