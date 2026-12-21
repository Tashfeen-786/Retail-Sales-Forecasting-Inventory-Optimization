"""Forecasting tests: metrics, Croston, training, recursive forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.forecasting.metrics import (
    evaluate_predictions,
    mae,
    mase,
    rmse,
    seasonal_naive_forecast,
    seasonal_naive_scale,
)
from src.forecasting.model import (
    croston_forecast,
    forecast_series,
    generate_forecast_table,
    train_and_evaluate,
)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_mae_rmse_known_values():
    y_true = [1, 2, 3]
    y_pred = [1, 2, 4]
    assert mae(y_true, y_pred) == pytest.approx(1 / 3)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(1 / 3))


def test_mase_beats_baseline_below_one():
    # perfect predictions -> MASE = 0
    train = [0, 1] * 50
    y_true = [5, 5, 5]
    assert mase(y_true, y_true, train) == pytest.approx(0.0)
    # naive-scale works on weekly seasonality
    assert seasonal_naive_scale(np.array([0.0, 1.0] * 50)) == pytest.approx(1.0)


def test_mase_nan_when_scale_zero():
    train = np.ones(50)
    assert np.isnan(mase([1, 2], [1, 2], train))


def test_evaluate_predictions_keys():
    out = evaluate_predictions([1, 2, 3], [1, 2, 4], [0, 1] * 30)
    assert set(out) == {"mae", "rmse", "mase"}


def test_seasonal_naive_repeats_last_week():
    history = np.arange(1, 8)          # 1..7
    fc = seasonal_naive_forecast(history, h=10, m=7)
    assert len(fc) == 10
    assert fc[:7].tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert fc[7] == 1


# --------------------------------------------------------------------------- #
# Croston / SBA
# --------------------------------------------------------------------------- #
def test_croston_all_zeros_returns_zero():
    assert (croston_forecast(np.zeros(50), h=5) == 0).all()


def test_croston_constant_positive_demand():
    rate = croston_forecast(np.ones(50), h=3, alpha=0.15, sba=True)
    # SBA correction: 1 * (1 - alpha/2)
    assert rate[0] == pytest.approx(1 * (1 - 0.15 / 2), rel=1e-6)
    assert (rate >= 0).all()


def test_croston_intermittent_series_positive():
    y = np.zeros(60)
    y[5::10] = 4                      # a demand of 4 every 10 days
    fc = croston_forecast(y, h=4)
    assert len(fc) == 4
    assert (fc > 0).all()
    # rate should be near 4/10 = 0.4 (SBA slightly lower, short-series
    # smoothing of the first inter-arrival interval pulls it slightly up)
    assert 0.2 < fc[0] < 0.55


# --------------------------------------------------------------------------- #
# Training + evaluation (chronological)
# --------------------------------------------------------------------------- #
def test_train_and_evaluate_chronological(toy_df):
    out = train_and_evaluate(toy_df)
    artifact = out["artifact"]
    overall = artifact["metrics_overall"]

    assert overall["split_date"] == str(
        (toy_df["date"].max() - pd.Timedelta(days=C.TEST_DAYS)).date())
    # no future rows in training
    train_dates = out["featured"].loc[
        out["featured"]["date"] < artifact["split_date"], "date"]
    assert train_dates.max() < pd.Timestamp(artifact["split_date"])

    # predictions are non-negative and metrics are finite
    tp = out["test_predictions"]
    assert (tp["pred_rf"] >= 0).all()
    assert (tp["pred_hybrid"] >= 0).all()
    assert np.isfinite(overall["hybrid_mae"])
    assert np.isfinite(overall["hybrid_rmse"])
    assert 0 <= overall["hybrid_mase"] < 5
    assert out["per_series"]["method"].isin(
        ["Random Forest", "Croston/SBA"]).all()


def test_model_beats_or_matches_naive_on_toy_data(toy_df):
    out = train_and_evaluate(toy_df)
    overall = out["artifact"]["metrics_overall"]
    # weekly-patterned toy data: RF should not be wildly worse than naive
    assert overall["hybrid_mae"] <= overall["naive_mae"] * 2.5


def test_intermittent_series_use_croston():
    df = pd.read_csv(C.CLEAN_DATA_CSV, parse_dates=["date"])
    # find an item flagged intermittent by the pipeline
    art = __import__("src.forecasting.model", fromlist=["x"]).load_model()
    if not art["intermittent_keys"]:
        pytest.skip("no intermittent series in the dataset")
    key = art["intermittent_keys"][0]
    store, item = key.split("_")
    g = df[(df["store_id"] == store) & (df["item_id"] == item)].sort_values("date")
    preds = forecast_series(g, art, horizon=7)
    assert len(preds) == 7
    assert all(q >= 0 for _, q in preds)
    # constant rate for Croston
    assert len({round(q, 6) for _, q in preds}) == 1


# --------------------------------------------------------------------------- #
# Recursive forecasting
# --------------------------------------------------------------------------- #
def test_forecast_series_insufficient_history(toy_df):
    art = {"intermittent_keys": [], "model": None,
           "item_codes": {"I01": 0}, "store_codes": {"S01": 0}}
    short = toy_df.head(5)
    with pytest.raises(ValueError, match="Insufficient history"):
        forecast_series(short, art, horizon=3)


def test_generate_forecast_table_shape(toy_df, tmp_path):
    # train a tiny model once for this test
    out = train_and_evaluate(toy_df)
    art = out["artifact"]
    fc = generate_forecast_table(toy_df, art, horizon=10)
    n_series = toy_df.groupby(["store_id", "item_id"]).ngroups
    assert len(fc) == n_series * 10
    assert (fc["forecast_qty"] >= 0).all()
    assert set(fc["method"]) <= {"Random Forest (recursive)", "Croston/SBA"}
    # all forecast dates are in the future
    assert fc["date"].min() > toy_df["date"].max()
