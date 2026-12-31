"""Deciding when to retrain on new engines, and whether to keep the result.

Plain functions without Prefect, so they can be tested on their own. The flow
that runs them is in pipeline.py.
"""

import json
from pathlib import Path

import pandas as pd

from predictive_maintenance_mlops import config, train
from predictive_maintenance_mlops.data import load_cmapss, stack_engines
from predictive_maintenance_mlops.features import add_rul, build_features
from predictive_maintenance_mlops.metrics import rmse
from predictive_maintenance_mlops.monitoring import drift_report
from predictive_maintenance_mlops.predict import Predictor
from predictive_maintenance_mlops.split import split_by_unit

# How much worse the new model may get on the original FD001 test engines.
MAX_LOSS_ON_OLD = 1.05


def trained_on(models_dir: Path) -> list[str]:
    """Subsets the current model has learned from, or [] if there is no model."""
    path = models_dir / "metadata.json"
    if not path.exists():
        return []
    metadata = json.loads(path.read_text())
    return metadata.get("trained_on", [metadata["subset"]])


def check_drift(known: list[str], new_data: str, data_dir: Path) -> dict:
    """Compare the new engines with everything the current model was trained on."""
    reference = stack_engines([load_cmapss(s, "train", data_dir) for s in known])
    new = load_cmapss(new_data, "train", data_dir)
    return drift_report(reference, new, config.USED_SENSORS)


def split_new_engines(subset: str, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Engines to learn from, and held-out engines to judge the new model on."""
    return split_by_unit(load_cmapss(subset, "train", data_dir))


def train_candidate(
    known: list[str],
    new_data: str,
    data_dir: Path,
    work_dir: Path,
    use_mlflow: bool = True,
) -> dict:
    """Train on the old engines plus the part of the new ones we learn from."""
    base, *earlier = known
    added = list(dict.fromkeys([*earlier, new_data]))
    extra = stack_engines([split_new_engines(s, data_dir)[0] for s in added])
    return train.run(
        subset=base,
        data_dir=data_dir,
        models_dir=work_dir,
        use_mlflow=use_mlflow,
        extra=extra,
        extra_subsets=tuple(added),
    )


def error_on_engines(models_dir: Path, engines: pd.DataFrame) -> float:
    """RMSE of a saved model over every cycle of these run-to-failure engines."""
    p = Predictor.from_dir(models_dir)
    df = build_features(add_rul(engines, p.cap), sensors=p.sensors, window=p.window)
    return rmse(df["rul"], train.predict_clipped(p.model, df[p.features]))


def compare(current_dir: Path, candidate_dir: Path, holdout: pd.DataFrame) -> dict:
    """The candidate has to be better on new engines it has never seen, without
    forgetting the engines the current model already handles."""

    def old_test_rmse(models_dir: Path) -> float:
        metadata = json.loads((models_dir / "metadata.json").read_text())
        return metadata["test_metrics"]["rmse"]

    result = {
        "current_new": error_on_engines(current_dir, holdout),
        "candidate_new": error_on_engines(candidate_dir, holdout),
        "current_old": old_test_rmse(current_dir),
        "candidate_old": old_test_rmse(candidate_dir),
    }
    result["promote"] = (
        result["candidate_new"] < result["current_new"]
        and result["candidate_old"] <= MAX_LOSS_ON_OLD * result["current_old"]
    )
    return result
