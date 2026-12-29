# Predictive Maintenance MLOps

Predicting how many cycles a turbofan engine has left before it fails, from its sensor readings. The data loading, features and evaluation metrics are in place. Model training comes next.

## Problem

Replacing an engine part too early wastes money, and replacing it too late risks a failure. An estimate of the remaining useful life (RUL) lets maintenance follow the actual condition of the engine.

This is a regression task: given an engine's sensor history up to now, predict the number of cycles until it fails.

## Dataset

The data is NASA's [C-MAPSS turbofan simulation](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (Saxena et al., 2008), with 3 operating settings and 21 sensors recorded per cycle. This project uses the FD001 subset: 100 training and 100 test engines, one operating condition and one fault mode.

Training engines run until they fail. Test engines are cut off earlier, and `RUL_FD001.txt` holds their true remaining life.

The files are not in the repo. This downloads them into `data/raw/`:

```bash
uv run python scripts/download_data.py
```

## Approach

The [EDA notebook](notebooks/01_eda_fd001.ipynb) has the plots behind these choices.

- **Sensors:** 7 of the 21 sensors are flat or nearly flat in FD001 and are dropped.
- **Target:** RUL is capped at 125 cycles. Wear only shows up in the last 100 to 150 cycles, so a healthy engine with 300 cycles left looks the same as one with 200.
- **Features:** each remaining sensor gets a rolling mean and standard deviation over the last 30 cycles. The window only looks back, and never mixes engines.
- **Validation:** 20% of the engines are held out as a group. Splitting by row would put cycle 100 of an engine in training and cycle 101 in validation, and the score would look better than it is.

Predictions are scored with RMSE, MAE and the PHM08 score. The PHM08 score penalises late predictions more than early ones, because an engine can fail before a late prediction triggers maintenance. Lower is better for all three.

## How to run

You need [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
uv run python scripts/download_data.py
uv run pytest
```

## Tests

The tests run on small synthetic files in the same format as the real ones, so they don't need the dataset.
