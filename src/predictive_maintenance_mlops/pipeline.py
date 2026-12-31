"""Retraining pipeline with Prefect.

new engines -> drift check -> retrain on old + new -> compare -> promote

C-MAPSS has no live feed, so one of its other subsets plays the part of new
engines arriving. FD003 (the default) adds a fault type that FD001 doesn't have.

Run once:
    uv run python -m predictive_maintenance_mlops.pipeline
    uv run python -m predictive_maintenance_mlops.pipeline --new-data FD002

Run on a schedule (every Monday 6:00), needs `prefect server start` running:
    uv run python -m predictive_maintenance_mlops.pipeline --serve
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from prefect import flow, get_run_logger, task

from predictive_maintenance_mlops import config, retraining, train
from predictive_maintenance_mlops.data import SUBSETS

check_drift = task(retraining.check_drift)
train_candidate = task(retraining.train_candidate, retries=1)
compare = task(retraining.compare)


@task
def promote(work_dir: Path, models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "metadata.json"):
        shutil.copy2(work_dir / name, models_dir / name)


@flow(name="rul-retraining")
def retraining_flow(
    new_data: str = "FD003",
    data_dir: Path = config.DATA_DIR,
    models_dir: Path = config.MODELS_DIR,
    force: bool = False,
) -> str:
    logger = get_run_logger()

    known = retraining.trained_on(models_dir)
    if not known:
        logger.info("No model yet, training the first one on FD001")
        train.run(data_dir=data_dir, models_dir=models_dir)
        known = retraining.trained_on(models_dir)

    drift = check_drift(known, new_data, data_dir)
    logger.info(
        "%d of %d sensors drifted in %s",
        drift["n_drifted"],
        drift["n_features"],
        new_data,
    )
    if not force and not drift["retrain_recommended"]:
        logger.info("The new engines look like the training data, no retraining")
        return "skipped"

    with tempfile.TemporaryDirectory(prefix="rul-candidate-") as tmp:
        work_dir = Path(tmp)
        train_candidate(known, new_data, data_dir, work_dir)
        _, holdout = retraining.split_new_engines(new_data, data_dir)
        result = compare(models_dir, work_dir, holdout)
        logger.info(
            "RMSE on unseen new engines %.2f -> %.2f, on FD001 test %.2f -> %.2f",
            result["current_new"],
            result["candidate_new"],
            result["current_old"],
            result["candidate_old"],
        )
        if not result["promote"]:
            return "kept"
        promote(work_dir, models_dir)
        return "promoted"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-data", default="FD003", choices=SUBSETS)
    parser.add_argument("--serve", action="store_true", help="run weekly schedule")
    parser.add_argument("--force", action="store_true", help="retrain regardless")
    args = parser.parse_args()
    if args.serve:
        retraining_flow.serve(
            name="weekly",
            cron="0 6 * * 1",
            parameters={"new_data": args.new_data},
        )
    else:
        print(retraining_flow(new_data=args.new_data, force=args.force))
