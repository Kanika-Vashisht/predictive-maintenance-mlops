"""Train candidate models, compare them on a validation split, keep the best.

Usage:
    uv run rul-train                # FD001, logs to a local MLflow store
    uv run rul-train --no-mlflow    # skip tracking (e.g. quick experiments)

Set MLFLOW_TRACKING_URI to log to a server instead (see docker-compose.yml).
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from predictive_maintenance_mlops import config
from predictive_maintenance_mlops.data import (
    load_cmapss,
    load_test_rul,
    stack_engines,
)
from predictive_maintenance_mlops.features import (
    add_rul,
    build_features,
    feature_columns,
    last_cycle_per_unit,
)
from predictive_maintenance_mlops.metrics import all_metrics
from predictive_maintenance_mlops.split import split_by_unit


@dataclass
class Candidate:
    name: str
    model: object
    features: list[str]
    params: dict


def candidates() -> list[Candidate]:
    raw = ["cycle", *config.USED_SENSORS]
    engineered = feature_columns()
    rs = config.RANDOM_STATE
    return [
        Candidate(
            "ridge_raw",
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            raw,
            {"alpha": 1.0},
        ),
        Candidate(
            "random_forest",
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=rs
            ),
            engineered,
            {"n_estimators": 200, "min_samples_leaf": 5},
        ),
        Candidate(
            "xgboost",
            XGBRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=rs,
            ),
            engineered,
            {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 5},
        ),
    ]


def prepare(subset: str, data_dir: Path, extra: pd.DataFrame | None = None):
    raw = load_cmapss(subset, "train", data_dir)
    if extra is not None:
        raw = stack_engines([raw, extra])
    train = build_features(add_rul(raw))
    test = last_cycle_per_unit(build_features(load_cmapss(subset, "test", data_dir)))
    test["rul"] = test["unit"].map(load_test_rul(subset, data_dir))
    return train, test


def sensor_limits(train: pd.DataFrame, margin: float = 0.5) -> dict[str, list[float]]:
    """Plausible range per sensor: training min/max plus half that range each side.

    Saved with the model so the API can refuse readings the model never saw
    anything like, such as a dead sensor that sends zeros.
    """
    low, high = train[config.USED_SENSORS].min(), train[config.USED_SENSORS].max()
    pad = margin * (high - low)
    return {
        s: [float(low[s] - pad[s]), float(high[s] + pad[s])]
        for s in config.USED_SENSORS
    }


def predict_clipped(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(X), 0, config.RUL_CAP)


def run(
    subset: str = "FD001",
    data_dir: Path = config.DATA_DIR,
    models_dir: Path = config.MODELS_DIR,
    use_mlflow: bool = True,
    extra: pd.DataFrame | None = None,
    extra_subsets: tuple[str, ...] = (),
) -> dict:
    """Train on `subset`, plus the engines in `extra` when retraining."""
    train, test = prepare(subset, data_dir, extra)
    fit_df, val_df = split_by_unit(train)
    # The official test labels are not capped, so we score against the real RUL
    # but clip predictions to the cap. That is the usual setup in papers on
    # this dataset and keeps numbers comparable.
    y_test = test["rul"]

    mlflow = None
    if use_mlflow:
        import mlflow  # only installed in the "train" group

        # MLflow prints emoji with run links when it logs to a server. On Windows
        # the console encoding (cp1252) can't print them and training crashes.
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")

        mlflow.set_tracking_uri(
            os.getenv(
                "MLFLOW_TRACKING_URI", f"sqlite:///{config.PROJECT_ROOT}/mlflow.db"
            )
        )
        mlflow.set_experiment(f"rul-{subset.lower()}")

    results = []
    for cand in candidates():
        cand.model.fit(fit_df[cand.features], fit_df["rul"])
        val_metrics = all_metrics(
            val_df["rul"], predict_clipped(cand.model, val_df[cand.features])
        )
        test_metrics = all_metrics(
            y_test, predict_clipped(cand.model, test[cand.features])
        )
        results.append((cand, val_metrics, test_metrics))
        print(
            f"{cand.name:<14} val RMSE {val_metrics['rmse']:6.2f}   "
            f"test RMSE {test_metrics['rmse']:6.2f}   "
            f"test score {test_metrics['nasa_score']:8.1f}"
        )

        if mlflow:
            with mlflow.start_run(run_name=cand.name):
                mlflow.log_params(
                    {
                        **cand.params,
                        "subset": subset,
                        "rul_cap": config.RUL_CAP,
                        "window": config.WINDOW,
                        "n_features": len(cand.features),
                        "n_engines": train["unit"].nunique(),
                    }
                )
                mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    # Pick on validation only. The test set is for reporting, not for choosing.
    best, best_val, best_test = min(results, key=lambda r: r[1]["rmse"])

    # Refit the winner on all training engines before saving it.
    best.model.fit(train[best.features], train["rul"])
    final_test = all_metrics(y_test, predict_clipped(best.model, test[best.features]))

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.model, models_dir / "model.joblib")
    metadata = {
        "model_name": best.name,
        "subset": subset,
        "trained_on": [subset, *extra_subsets],
        "features": best.features,
        "sensors": config.USED_SENSORS,
        "sensor_limits": sensor_limits(train),
        "window": config.WINDOW,
        "rul_cap": config.RUL_CAP,
        "val_metrics": best_val,
        "test_metrics": final_test,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": datetime.now(UTC).strftime("%Y%m%d%H%M%S"),
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if mlflow:
        # The same two files the API loads, so any logged run can be served.
        with mlflow.start_run(run_name=f"final-{best.name}"):
            mlflow.log_params({**best.params, "trained_on": metadata["trained_on"]})
            mlflow.log_metrics({f"test_{k}": v for k, v in final_test.items()})
            for name in ("model.joblib", "metadata.json"):
                mlflow.log_artifact(str(models_dir / name), "model")

    print(f"\nSaved {best.name} -> {models_dir / 'model.joblib'}")
    print(f"Test after refit: {json.dumps(final_test)}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    run(subset=args.subset, use_mlflow=not args.no_mlflow)


if __name__ == "__main__":
    main()
