"""
Forecast evaluation metrics: MAE, RMSE and MASE.

MASE (Mean Absolute Scaled Error) compares the model against a seasonal-naive
baseline scaled by the in-sample seasonal-naive error (weekly seasonality,
m = 7 for daily data):

    MASE = MAE(model) / MAE(seasonal naive on training data)

MASE < 1  -> model beats the seasonal-naive baseline.
"""

from __future__ import annotations

import numpy as np

from src import config as C


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def seasonal_naive_scale(y_train, m: int = C.MASE_SEASONALITY) -> float:
    """In-sample error of the seasonal-naive method (used to scale MASE)."""
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= m:
        return float("nan")
    diffs = np.abs(y_train[m:] - y_train[:-m])
    scale = float(np.mean(diffs))
    return scale


def mase(y_true, y_pred, y_train, m: int = C.MASE_SEASONALITY) -> float:
    """Mean Absolute Scaled Error vs. seasonal naive (period m)."""
    scale = seasonal_naive_scale(y_train, m)
    if not np.isfinite(scale) or scale == 0:
        return float("nan")
    return mae(y_true, y_pred) / scale


def seasonal_naive_forecast(y_history, h: int, m: int = C.MASE_SEASONALITY):
    """Seasonal-naive forecast: repeat the last m observed values."""
    y_history = np.asarray(y_history, dtype=float)
    if len(y_history) < m:
        # not enough history for weekly seasonality -> simple mean fallback
        val = float(np.mean(y_history)) if len(y_history) else 0.0
        return np.full(h, val)
    tail = y_history[-m:]
    reps = int(np.ceil(h / m))
    return np.tile(tail, reps)[:h]


def evaluate_predictions(y_true, y_pred, y_train) -> dict:
    """Return {"mae", "rmse", "mase"} for one series/segment."""
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mase": mase(y_true, y_pred, y_train),
    }
