"""Evaluation metrics for RUL prediction."""

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_pred - y_true)))


def nasa_score(y_true, y_pred) -> float:
    """Scoring function from the PHM08 challenge (Saxena et al., 2008).

    It is asymmetric on purpose: predicting a failure too late (d > 0) costs
    more than predicting it too early, because a late prediction means the
    engine can fail before maintenance happens. Lower is better.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    penalties = np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)
    return float(np.sum(penalties))


def all_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
    }
