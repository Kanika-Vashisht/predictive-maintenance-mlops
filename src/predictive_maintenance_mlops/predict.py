"""Load a trained model and predict RUL from an engine's sensor history."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from predictive_maintenance_mlops import config
from predictive_maintenance_mlops.features import build_features


class Predictor:
    def __init__(self, model, metadata: dict):
        self.model = model
        self.metadata = metadata
        self.sensors: list[str] = metadata["sensors"]
        self.limits: dict[str, list[float]] = metadata["sensor_limits"]
        self.features: list[str] = metadata["features"]
        self.window: int = metadata["window"]
        self.cap: int = metadata["rul_cap"]

    @classmethod
    def from_dir(cls, models_dir: Path) -> "Predictor":
        model = joblib.load(models_dir / "model.joblib")
        metadata = json.loads((models_dir / "metadata.json").read_text())
        return cls(model, metadata)

    def implausible_readings(self, history: pd.DataFrame) -> list[str]:
        """Describe every reading outside the limits saved at training time.

        Written as `not (low <= x <= high)` so that NaN is caught as well.
        """
        problems = []
        for row in history.to_dict("records"):
            for sensor in self.sensors:
                low, high = self.limits[sensor]
                if not (low <= row[sensor] <= high):
                    problems.append(
                        f"{sensor} is {row[sensor]:g} at cycle {row['cycle']}, "
                        f"expected {low:.1f} to {high:.1f}"
                    )
        return problems

    def predict_history(self, history: pd.DataFrame) -> float:
        """Predict RUL at the last cycle of one engine's history.

        `history` needs a `cycle` column and every sensor the model was trained
        on. Rows can arrive in any order; we sort by cycle.
        """
        df = history.copy()
        df["unit"] = 0
        feats = build_features(df, sensors=self.sensors, window=self.window)
        last = feats.iloc[[-1]][self.features]
        pred = float(self.model.predict(last)[0])
        return float(np.clip(pred, 0, self.cap))


def download_from_s3(uri: str, target_dir: Path) -> None:
    """Fetch model.joblib and metadata.json from s3://bucket/prefix/."""
    import boto3

    bucket, _, prefix = uri.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3")
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "metadata.json"):
        key = f"{prefix.rstrip('/')}/{name}" if prefix else name
        s3.download_file(bucket, key, str(target_dir / name))


def load_predictor() -> Predictor | None:
    """Load from MODEL_DIR, pulling from MODEL_S3_URI first if it is set."""
    models_dir = Path(os.getenv("MODEL_DIR", config.MODELS_DIR))
    s3_uri = os.getenv("MODEL_S3_URI")
    if s3_uri:
        download_from_s3(s3_uri, models_dir)
    if not (models_dir / "model.joblib").exists():
        return None
    return Predictor.from_dir(models_dir)
