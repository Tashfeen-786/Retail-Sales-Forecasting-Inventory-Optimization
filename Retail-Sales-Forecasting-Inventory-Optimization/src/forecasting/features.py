"""
Feature engineering for demand forecasting.

Features are built independently for every store x product combination and
strictly use only information available *before* the day being predicted:

    lag_1, lag_7, lag_14            - past sales (shifted, never contemporaneous)
    rollmean_7, rollmean_14         - rolling means ending the previous day
    rollstd_7,  rollstd_14          - rolling std ending the previous day
    dow, week_of_year, month        - calendar features (known in advance)
    on_promo, discount_pct          - promotion state of the day (planned)
    item_code, store_code           - categorical identifiers for the global model

Cold-start rows (first 14 days of each series) carry NaN lags and are dropped
before training - counted and reported, never silently ignored.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config as C  # noqa: E402

FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14",
    "rollmean_7", "rollmean_14",
    "rollstd_7", "rollstd_14",
    "dow", "week_of_year", "month",
    "on_promo", "discount_pct",
    "item_code", "store_code",
]


def _series_features(g: pd.DataFrame) -> pd.DataFrame:
    """Build lag / rolling / calendar features for ONE store-product series."""
    g = g.sort_values("date").copy()
    q = g["qty_sold"]

    # lags (past sales only)
    for lag in C.LAGS:
        g[f"lag_{lag}"] = q.shift(lag)

    # rolling statistics ending the previous day (shift(1) prevents leakage)
    for w in C.ROLLING_WINDOWS:
        g[f"rollmean_{w}"] = q.shift(1).rolling(w).mean()
        g[f"rollstd_{w}"] = q.shift(1).rolling(w).std()

    # calendar features (known in advance - no leakage)
    g["dow"] = g["date"].dt.dayofweek
    g["week_of_year"] = g["date"].dt.isocalendar().week.astype(int)
    g["month"] = g["date"].dt.month
    return g


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add forecasting features to the cleaned dataset.

    Returns (featured_dataframe, info_dict).
    `info` reports rows added / dropped as cold-start (insufficient history).
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # categorical codes fitted on the dataset (stable for model persistence)
    item_codes = {v: i for i, v in enumerate(sorted(df["item_id"].unique()))}
    store_codes = {v: i for i, v in enumerate(sorted(df["store_id"].unique()))}
    df["item_code"] = df["item_id"].map(item_codes).astype(int)
    df["store_code"] = df["store_id"].map(store_codes).astype(int)

    featured = (
        df.groupby(["store_id", "item_id"], group_keys=False)
        .apply(_series_features, include_groups=False)
        .reset_index()
    )
    # groupby.apply can drop the grouping cols depending on pandas version
    for col in ["store_id", "item_id"]:
        if col not in featured.columns:
            featured[col] = df[col]

    rows_before = len(featured)
    n_cold = int(featured[FEATURE_COLS].isna().any(axis=1).sum())
    featured = featured.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    featured[FEATURE_COLS] = featured[FEATURE_COLS].astype(float)

    info = {
        "rows_before": rows_before,
        "rows_after": len(featured),
        "cold_start_rows_dropped": n_cold,
        "feature_cols": FEATURE_COLS,
        "item_codes": item_codes,
        "store_codes": store_codes,
        "n_series": int(featured.groupby(["store_id", "item_id"]).ngroups),
    }
    return featured, info


def build_feature_row(
    history: pd.DataFrame,
    target_date: pd.Timestamp,
    item_code: int,
    store_code: int,
) -> pd.DataFrame:
    """Build a single feature row for `target_date` from past actuals.

    `history` must contain columns [date, qty_sold, on_promo, discount_pct]
    covering at least the 14 days BEFORE `target_date`.
    """
    hist = history[history["date"] < target_date].sort_values("date")
    q = hist["qty_sold"]
    if len(q) < 14:
        raise ValueError("Insufficient history (<14 days) to build features.")

    row = {
        "lag_1": q.iloc[-1],
        "lag_7": q.iloc[-7],
        "lag_14": q.iloc[-14],
        "rollmean_7": q.iloc[-7:].mean(),
        "rollmean_14": q.iloc[-14:].mean(),
        "rollstd_7": q.iloc[-7:].std(ddof=1),
        "rollstd_14": q.iloc[-14:].std(ddof=1),
        "dow": target_date.dayofweek,
        "week_of_year": int(target_date.isocalendar().week),
        "month": target_date.month,
        "on_promo": 0.0,        # future promotion calendar assumed empty
        "discount_pct": 0.0,    # (documented assumption)
        "item_code": float(item_code),
        "store_code": float(store_code),
    }
    return pd.DataFrame([row], columns=FEATURE_COLS)
