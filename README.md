# Predictive Maintenance MLOps

Predicting how many cycles a turbofan engine has left before it fails, from its sensor readings. The best model so far is XGBoost, with a test RMSE of 16.7 cycles on NASA's FD001 dataset.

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
- **Features:** each remaining sensor gets a rolling mean and standard deviation over the last 30 cycles, which had a lower validation RMSE than 10 or 20. The window only looks back, and never mixes engines.
- **Validation:** 20% of the engines are held out as a group. Splitting by row would put cycle 100 of an engine in training and cycle 101 in validation, and the score would look better than it is.

Predictions are scored with RMSE, MAE and the PHM08 score. The PHM08 score penalises late predictions more than early ones, because an engine can fail before a late prediction triggers maintenance. Lower is better for all three.

## Results

Scores on FD001. The test columns use one prediction per test engine, made at its last recorded cycle.

| Model | Validation RMSE | Test RMSE | Test PHM08 score |
|---|---:|---:|---:|
| Ridge on raw sensors | 17.37 | 22.35 | 1292 |
| Random forest | 15.20 | 18.32 | 554 |
| **XGBoost** | **14.19** | **16.49** | **398** |

XGBoost wins on validation RMSE, so it is trained again on all 100 training engines and saved. That final model has a test RMSE of 16.74, an MAE of 12.55 and a PHM08 score of 426.

Published deep learning results on FD001 are roughly between 12 and 16 RMSE (about 16 for the LSTM in Zheng et al., 2017, and about 12.6 for the CNN in Li et al., 2018), so there is room to improve.

## How to run

You need [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
uv run python scripts/download_data.py
uv run rul-train
uv run pytest
```

`rul-train` compares the three models, logs every run to MLflow and saves the best one to `models/`. To look at the runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Tests

The tests run on small synthetic files in the same format as the real ones, so they don't need the dataset.

## Limitations

- Only FD001 is covered. The other subsets have more operating conditions or fault modes, and would need normalisation per condition.
- With 100 test engines, a difference of 1 or 2 RMSE between models doesn't say much.
