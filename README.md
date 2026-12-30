# Predictive Maintenance MLOps

[![CI](https://github.com/Kanika-Vashisht/predictive-maintenance-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Kanika-Vashisht/predictive-maintenance-mlops/actions/workflows/ci.yml)

Predicting how many cycles a turbofan engine has left before it fails, from its sensor readings. An XGBoost model (test RMSE 16.7 cycles on NASA's FD001 dataset) is served with FastAPI and Docker. A retraining pipeline checks new data for drift, and Terraform describes the AWS setup.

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

`rul-train` compares the three models, logs every run to MLflow and saves the best one to `models/`. After that, start the API and an MLflow server with Docker:

```bash
docker compose up --build
```

The API docs are at http://localhost:8000/docs and MLflow is at http://localhost:5000. To log training runs to that server, set `MLFLOW_TRACKING_URI=http://localhost:5000` before running `rul-train`.

## API

`POST /predict` takes the sensor history of one engine and returns the predicted RUL at its last cycle. The page at http://localhost:8000/docs has two example requests you can edit and send. To send the full history of test engine 34 from Python:

```python
import httpx

from predictive_maintenance_mlops.config import USED_SENSORS
from predictive_maintenance_mlops.data import load_cmapss

engine = load_cmapss("FD001", "test").query("unit == 34")
readings = [
    {"cycle": row["cycle"], "sensors": {s: row[s] for s in USED_SENSORS}}
    for row in engine.to_dict("records")
]
response = httpx.post("http://localhost:8000/predict", json={"readings": readings})
print(response.json())
```

The prediction is about 6 cycles, and the true value is 7. Requests with missing sensors, duplicate cycles or implausible values get a 422 error that says what is wrong. The allowed range for each sensor comes from the training data and is saved with the model, so a dead sensor that sends zeros is refused instead of scored. `GET /health` shows whether a model is loaded, and `GET /model` returns its version and test scores.

The Docker image does not contain the model. The container reads it from the mounted `models/` folder, or downloads it from S3 if `MODEL_S3_URI` is set.

## Drift and retraining

A model trained on old data gets worse when new data looks different. `rul-drift` compares the sensors in two datasets with a Kolmogorov-Smirnov test and the population stability index (PSI). A sensor counts as drifted if its PSI is above 0.25 and the p-value is below 0.01. Both are needed because, with thousands of rows, the KS test alone flags differences too small to matter.

```bash
uv run rul-drift
```

| Scenario | Drifted sensors | Retraining recommended |
|---|---:|---|
| Unseen FD001 engines | 0 of 14 | no |
| One sensor shifted by 2 standard deviations | 1 of 14 | no |
| FD002, with six operating conditions | 14 of 14 | yes |

Retraining is recommended once 30% of the sensors have drifted. The Prefect flow runs this check, trains again if needed, and replaces the saved model only if the new one has a lower test RMSE.

```bash
uv run python -m predictive_maintenance_mlops.pipeline           # once
uv run python -m predictive_maintenance_mlops.pipeline --serve   # every Monday
```

Evidently is a common choice for drift reports, but version 0.7.23 fails with pandas 3. The checks here use scipy instead.

## Deployment on AWS

The Terraform files in `infra/terraform` describe the setup in Frankfurt (eu-central-1): an S3 bucket for the model, an ECR repository for the image, and one ECS Fargate task that runs the API. The task may only read from the model bucket. This setup has not been deployed yet.

```bash
cd infra/terraform
terraform init
terraform apply
```

Then push the Docker image to ECR and upload the model. `terraform output` prints the repository URL and the bucket name.

```bash
aws ecr get-login-password --region eu-central-1 | docker login --username AWS --password-stdin <ecr_repository_url>
docker build -t <ecr_repository_url>:latest ../..
docker push <ecr_repository_url>:latest
aws s3 cp ../../models/ s3://<model_bucket>/fd001/latest/ --recursive
aws ecs update-service --region eu-central-1 --cluster rul-turbofan --service rul-turbofan-api --force-new-deployment
```

`terraform destroy` removes everything again, so it doesn't keep costing money.

## Tests

The tests run on small synthetic files in the same format as the real ones, so they don't need the dataset. GitHub Actions runs the linter and the tests on every pull request, then builds the Docker image and checks that the API starts.

## Limitations

- Only FD001 is covered. The other subsets have more operating conditions or fault modes, and would need normalisation per condition.
- With 100 test engines, a difference of 1 or 2 RMSE between models doesn't say much.
- The API has no authentication.
- The drift scenarios are simulated, because there is no live sensor feed.
- The pipeline compares models on the C-MAPSS test set. With real data, each comparison should use newly labelled engines, otherwise the choice slowly overfits to the test set.
