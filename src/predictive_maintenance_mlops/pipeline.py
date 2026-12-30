"""Retraining pipeline with Prefect.

check drift -> train candidates -> compare with current model -> promote

Run once:
    uv run python -m predictive_maintenance_mlops.pipeline

Run on a schedule (every Monday 6:00), needs `prefect server start` running:
    uv run python -m predictive_maintenance_mlops.pipeline --serve
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from prefect import flow, get_run_logger, task

from predictive_maintenance_mlops import config, train
from predictive_maintenance_mlops.data import load_cmapss
from predictive_maintenance_mlops.monitoring import drift_report


@task
def check_drift(data_dir: Path) -> dict:
    df = load_cmapss("FD001", "train", data_dir)
    # In a real setup "current" would be last week's sensor data from the fleet.
    # Here we just compare two halves of the fleet so the flow has something
    # to run on.
    ref, cur = df[df["unit"] <= 70], df[df["unit"] > 70]
    return drift_report(ref, cur, config.USED_SENSORS)


@task(retries=1)
def train_candidate(data_dir: Path, work_dir: Path) -> dict:
    return train.run(data_dir=data_dir, models_dir=work_dir)


@task
def current_metrics(models_dir: Path) -> dict | None:
    meta = models_dir / "metadata.json"
    return json.loads(meta.read_text())["test_metrics"] if meta.exists() else None


@task
def promote(work_dir: Path, models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "metadata.json"):
        shutil.copy2(work_dir / name, models_dir / name)


@flow(name="rul-retraining")
def retraining_flow(
    data_dir: Path = config.DATA_DIR,
    models_dir: Path = config.MODELS_DIR,
    force: bool = False,
) -> str:
    logger = get_run_logger()

    drift = check_drift(data_dir)
    logger.info("Drifted features: %s", drift["drifted_features"] or "none")
    if (
        not force
        and not drift["retrain_recommended"]
        and (models_dir / "model.joblib").exists()
    ):
        logger.info("No significant drift and a model exists, skipping retraining")
        return "skipped"

    work_dir = Path(tempfile.mkdtemp(prefix="rul-candidate-"))
    candidate = train_candidate(data_dir, work_dir)
    current = current_metrics(models_dir)

    new_rmse = candidate["test_metrics"]["rmse"]
    if current is not None and new_rmse >= current["rmse"]:
        logger.info(
            "Candidate RMSE %.2f is not better than %.2f, keeping current",
            new_rmse,
            current["rmse"],
        )
        return "kept"

    promote(work_dir, models_dir)
    logger.info("Promoted %s (test RMSE %.2f)", candidate["model_name"], new_rmse)
    return "promoted"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="run weekly schedule")
    parser.add_argument("--force", action="store_true", help="retrain regardless")
    args = parser.parse_args()
    if args.serve:
        retraining_flow.serve(name="weekly", cron="0 6 * * 1")
    else:
        print(retraining_flow(force=args.force))
