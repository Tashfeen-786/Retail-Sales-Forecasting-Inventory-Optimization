"""
Demand forecasting models.

Main model      : RandomForestRegressor trained on engineered features
                  (one GLOBAL model across all store-product series).
Baseline        : Seasonal-naive (same weekday one week earlier, lag 7).
Intermittent    : Croston/SBA method for zero-heavy series
                  (zero-demand share >= INTERMITTENT_P0_THRESHOLD).
Evaluation      : chronological time-based split - the LAST TEST_DAYS days are
                  the hold-out window; future rows are never mixed into training.
Future forecast : recursive (multi-step) forecasting from the trained model.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config as C  # noqa: E402
from src.forecasting.features import (  # noqa: E402
    FEATURE_COLS,
    build_feature_row,
    build_features,
)
from src.forecasting.metrics import (  # noqa: E402
    evaluate_predictions,
    mae,
    mase,
    rmse,
    seasonal_naive_scale,
)


def series_key(store_id: str, item_id: str) -> str:
    return f"{store_id}_{item_id}"


# --------------------------------------------------------------------------- #
# Croston / SBA for intermittent demand
# --------------------------------------------------------------------------- #
def croston_forecast(y, h: int = 1, alpha: float = C.CROSTON_ALPHA,
                     sba: bool = True) -> np.ndarray:
    """Croston's method (optionally SBA bias-corrected) for zero-heavy series.

    Splits the series into non-zero demand sizes (z) and inter-arrival
    intervals (p), exponentially smooths each, and forecasts the rate z/p.
    SBA multiplies the rate by (1 - alpha/2) to correct Croston's bias.
    """
    y = np.asarray(y, dtype=float)
    pos = np.flatnonzero(y > 0)
    if len(pos) == 0:
        return np.zeros(h)                      # no demand at all -> 0 forecast

    z = y[pos]
    intervals = np.diff(np.concatenate(([0], pos))).astype(float)
    intervals[intervals == 0] = 1.0

    z_hat, p_hat = float(z[0]), float(intervals[0])
    for i in range(1, len(z)):
        z_hat = alpha * z[i] + (1 - alpha) * z_hat
        p_hat = alpha * intervals[i] + (1 - alpha) * p_hat

    rate = z_hat / p_hat if p_hat > 0 else 0.0
    if sba:
        rate *= (1 - alpha / 2)
    return np.full(h, max(rate, 0.0))


# --------------------------------------------------------------------------- #
# Intermittency detection
# --------------------------------------------------------------------------- #
def zero_demand_share(series: pd.Series) -> float:
    if len(series) == 0:
        return 1.0
    return float((series == 0).mean())


def classify_intermittent(train_series: pd.Series,
                          threshold: float = C.INTERMITTENT_P0_THRESHOLD) -> bool:
    return zero_demand_share(train_series) >= threshold


# --------------------------------------------------------------------------- #
# Training + chronological evaluation
# --------------------------------------------------------------------------- #
def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Train the global Random Forest and evaluate on the last hold-out window.

    Parameters
    ----------
    df : cleaned dataset (raw columns)

    Returns
    -------
    dict with keys:
      artifact        - persisted model bundle (joblib dictionary)
      test_predictions- dataframe: actual / rf / hybrid / naive per test row
      per_series      - dataframe with per-series metrics
      featured        - engineered dataframe (for reuse by the pipeline)
      feature_info    - metadata from feature engineering
    """
    featured, feature_info = build_features(df)

    split_date = featured["date"].max() - pd.Timedelta(days=C.TEST_DAYS)
    train = featured[featured["date"] < split_date].copy()
    test = featured[featured["date"] >= split_date].copy()

    # the model learns true (uncensored) demand only
    train_model_rows = train[train["stockout_flag"] == 0]
    if len(train_model_rows) < 100:
        raise ValueError("Not enough training rows after the chronological split.")

    rf = RandomForestRegressor(**C.RF_PARAMS)
    rf.fit(train_model_rows[FEATURE_COLS], train_model_rows["qty_sold"])
    test = test.copy()
    test["pred_rf"] = np.clip(rf.predict(test[FEATURE_COLS]), 0, None)

    # ---- per-series handling: baseline, intermittency, hybrid --------------
    full = df.sort_values(["store_id", "item_id", "date"]).copy()
    full["pred_naive_full"] = (
        full.groupby(["store_id", "item_id"])["qty_sold"]
        .shift(C.MASE_SEASONALITY)
    )

    pred_records = []
    per_series_records = []
    intermittent_keys: set[str] = set()
    warnings: list[str] = []

    for (store_id, item_id), g_test in test.groupby(["store_id", "item_id"]):
        key = series_key(store_id, item_id)
        g_train = train[(train["store_id"] == store_id)
                        & (train["item_id"] == item_id)]
        g_full = full[(full["store_id"] == store_id)
                      & (full["item_id"] == item_id)]

        if len(g_train) < 30:
            warnings.append(f"{key}: short history ({len(g_train)} train rows) "
                            f"- series skipped in evaluation.")
            continue

        # uncensored training demand (for intermittency + Croston + MASE scale)
        train_demand = g_train.loc[g_train["stockout_flag"] == 0, "qty_sold"]
        if len(train_demand) < 20:
            train_demand = g_train["qty_sold"]

        is_intermittent = classify_intermittent(train_demand)
        if is_intermittent:
            intermittent_keys.add(key)
            croston_rate = float(croston_forecast(train_demand.values, h=1)[0])
            g_test = g_test.copy()
            g_test["pred_hybrid"] = croston_rate
            method = "Croston/SBA"
        else:
            g_test = g_test.copy()
            g_test["pred_hybrid"] = g_test["pred_rf"]
            method = "Random Forest"

        # seasonal-naive baseline: value of the same weekday one week earlier
        naive_map = g_full.set_index("date")["pred_naive_full"]
        g_test["pred_naive"] = g_test["date"].map(naive_map)

        # evaluate on non-censored test rows (true demand observable)
        ev = g_test[g_test["stockout_flag"] == 0]
        if len(ev) < 5:
            ev = g_test
        y_true = ev["qty_sold"].values
        y_train = g_train["qty_sold"].values

        m_hybrid = evaluate_predictions(y_true, ev["pred_hybrid"].values, y_train)
        m_rf = evaluate_predictions(y_true, ev["pred_rf"].values, y_train)
        if ev["pred_naive"].notna().sum() >= 5:
            naive_ev = ev.dropna(subset=["pred_naive"])
            m_naive = evaluate_predictions(
                naive_ev["qty_sold"].values,
                naive_ev["pred_naive"].values,
                y_train,
            )
        else:
            m_naive = {"mae": np.nan, "rmse": np.nan, "mase": np.nan}

        residuals = y_true - ev["pred_hybrid"].values
        resid_std = float(np.std(residuals)) if len(residuals) > 1 else np.nan

        product_name = g_test["product_name"].iloc[0]
        category = g_test["category"].iloc[0]
        per_series_records.append({
            "store_id": store_id,
            "item_id": item_id,
            "product_name": product_name,
            "category": category,
            "method": method,
            "intermittent": bool(is_intermittent),
            "zero_share_train": round(zero_demand_share(train_demand), 3),
            "n_test_rows": int(len(ev)),
            "mae": round(m_hybrid["mae"], 3),
            "rmse": round(m_hybrid["rmse"], 3),
            "mase": round(m_hybrid["mase"], 3) if np.isfinite(m_hybrid["mase"]) else np.nan,
            "rf_mae": round(m_rf["mae"], 3),
            "rf_mase": round(m_rf["mase"], 3) if np.isfinite(m_rf["mase"]) else np.nan,
            "naive_mae": round(m_naive["mae"], 3) if np.isfinite(m_naive["mae"]) else np.nan,
            "naive_mase": round(m_naive["mase"], 3) if np.isfinite(m_naive["mase"]) else np.nan,
            "residual_std": round(resid_std, 3) if np.isfinite(resid_std) else np.nan,
        })

        g_test_out = ev[["date", "store_id", "item_id", "product_name",
                         "category", "qty_sold", "pred_rf", "pred_hybrid",
                         "pred_naive"]].rename(columns={"qty_sold": "actual"})
        pred_records.append(g_test_out)

    if not pred_records:
        raise ValueError("No series could be evaluated - check input data.")

    test_predictions = pd.concat(pred_records, ignore_index=True)
    per_series = pd.DataFrame(per_series_records)

    # ---- overall metrics ---------------------------------------------------
    y_t = test_predictions["actual"].values
    overall = {
        "split_date": str(split_date.date()),
        "test_days": C.TEST_DAYS,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test_predictions)),
        "n_series": int(len(per_series)),
        "n_intermittent_series": int(per_series["intermittent"].sum()),
        "hybrid_mae": round(mae(y_t, test_predictions["pred_hybrid"].values), 3),
        "hybrid_rmse": round(rmse(y_t, test_predictions["pred_hybrid"].values), 3),
        "hybrid_mase": round(float(np.nanmean(per_series["mase"].values)), 3),
        "rf_mae": round(mae(y_t, test_predictions["pred_rf"].values), 3),
        "rf_rmse": round(rmse(y_t, test_predictions["pred_rf"].values), 3),
        "rf_mase": round(float(np.nanmean(per_series["rf_mase"].values)), 3),
        "naive_mae": round(float(np.nanmean(per_series["naive_mae"].values)), 3),
        "naive_mase": round(float(np.nanmean(per_series["naive_mase"].values)), 3),
    }

    residual_std_global = float(np.std(
        test_predictions["actual"].values - test_predictions["pred_hybrid"].values))
    resid_by_series = {
        series_key(r["store_id"], r["item_id"]): (
            r["residual_std"] if np.isfinite(r["residual_std"])
            else residual_std_global)
        for _, r in per_series.iterrows()
    }

    artifact = {
        "model": rf,
        "feature_cols": FEATURE_COLS,
        "split_date": str(split_date.date()),
        "test_days": C.TEST_DAYS,
        "intermittent_keys": sorted(intermittent_keys),
        "residual_std_global": residual_std_global,
        "residual_std_by_series": resid_by_series,
        "item_codes": feature_info["item_codes"],
        "store_codes": feature_info["store_codes"],
        "metrics_overall": overall,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "rf_params": C.RF_PARAMS,
        "synthetic_data": True,
    }
    return {
        "artifact": artifact,
        "test_predictions": test_predictions,
        "per_series": per_series,
        "featured": featured,
        "feature_info": feature_info,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Recursive (multi-step) forecasting
# --------------------------------------------------------------------------- #
def forecast_series(
    history: pd.DataFrame,
    artifact: dict,
    horizon: int = C.FORECAST_HORIZON,
) -> list[tuple[pd.Timestamp, float]]:
    """Forecast one store-product series `horizon` days into the future.

    Regular series     : recursive RF forecasts - each prediction is appended
                         to the history and feeds the next step's features.
    Intermittent series: constant Croston/SBA rate.

    `history` needs columns [date, qty_sold] covering >= 14 past days.
    Predictions are clipped at 0 (negative demand is impossible).
    """
    history = history.sort_values("date")
    if len(history) < 14:
        raise ValueError("Insufficient history (<14 days) for forecasting.")

    store_id = str(history["store_id"].iloc[0])
    item_id = str(history["item_id"].iloc[0])
    key = series_key(store_id, item_id)

    last_date = history["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1),
                                 periods=horizon, freq="D")

    if key in artifact["intermittent_keys"]:
        demand = history.loc[history.get("stockout_flag", 0) == 0, "qty_sold"] \
            if "stockout_flag" in history.columns else history["qty_sold"]
        rate = float(croston_forecast(demand.values, h=1)[0])
        return [(d, rate) for d in future_dates]

    model = artifact["model"]
    item_code = artifact["item_codes"][item_id]
    store_code = artifact["store_codes"][store_id]

    state = history[["date", "qty_sold", "on_promo", "discount_pct"]].copy()
    results: list[tuple[pd.Timestamp, float]] = []
    for target_date in future_dates:
        row = build_feature_row(state, target_date, item_code, store_code)
        pred = float(max(model.predict(row)[0], 0.0))
        results.append((target_date, pred))
        state = pd.concat([
            state,
            pd.DataFrame([{
                "date": target_date,
                "qty_sold": pred,
                "on_promo": 0.0,
                "discount_pct": 0.0,
            }]),
        ], ignore_index=True)
    return results


def generate_forecast_table(
    df: pd.DataFrame,
    artifact: dict,
    horizon: int = C.FORECAST_HORIZON,
) -> pd.DataFrame:
    """Forecast every store-product series and return one tidy table."""
    df = df.sort_values(["store_id", "item_id", "date"])
    rows = []
    for (store_id, item_id), g in df.groupby(["store_id", "item_id"]):
        if len(g) < 14:
            continue  # graceful skip: not enough history
        try:
            preds = forecast_series(g, artifact, horizon=horizon)
        except Exception as exc:  # keep the pipeline resilient
            print(f"  ! forecast failed for {store_id}/{item_id}: {exc}")
            continue
        key = series_key(store_id, item_id)
        method = ("Croston/SBA" if key in artifact["intermittent_keys"]
                  else "Random Forest (recursive)")
        for d, q in preds:
            rows.append({
                "date": d,
                "store_id": store_id,
                "item_id": item_id,
                "product_name": g["product_name"].iloc[-1],
                "category": g["category"].iloc[-1],
                "forecast_qty": round(float(q), 2),
                "method": method,
            })
    out = pd.DataFrame(rows)
    return out.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)


def save_model(artifact: dict, path: str | Path = C.MODEL_JOBLIB) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)   # keeps the artifact small
    return path


def load_model(path: str | Path = C.MODEL_JOBLIB) -> dict:
    return joblib.load(Path(path))
