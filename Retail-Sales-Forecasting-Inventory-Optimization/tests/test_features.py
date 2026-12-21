"""Feature-engineering tests: correctness + no future leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting.features import (
    FEATURE_COLS,
    build_feature_row,
    build_features,
)


def test_required_feature_columns(toy_df):
    featured, info = build_features(toy_df)
    for col in FEATURE_COLS:
        assert col in featured.columns, f"missing feature: {col}"
    assert info["cold_start_rows_dropped"] > 0
    assert info["rows_after"] == info["rows_before"] - info["cold_start_rows_dropped"]


def test_no_cold_start_rows_remain(toy_df):
    featured, _ = build_features(toy_df)
    assert featured[FEATURE_COLS].notna().all().all()


def test_lags_are_correct(toy_df):
    featured, _ = build_features(toy_df)
    g = featured[(featured["store_id"] == "S01")
                 & (featured["item_id"] == "I01")].sort_values("date")
    raw = toy_df[(toy_df["store_id"] == "S01")
                 & (toy_df["item_id"] == "I01")].sort_values("date")
    qty_by_date = raw.set_index("date")["qty_sold"]

    for _, row in g.head(40).iterrows():
        d = row["date"]
        assert row["lag_1"] == qty_by_date[d - pd.Timedelta(days=1)]
        assert row["lag_7"] == qty_by_date[d - pd.Timedelta(days=7)]
        assert row["lag_14"] == qty_by_date[d - pd.Timedelta(days=14)]


def test_rolling_stats_exclude_current_day(toy_df):
    """rollmean_7 at day t must equal mean of days t-7..t-1 (no leakage)."""
    featured, _ = build_features(toy_df)
    g = featured[(featured["store_id"] == "S01")
                 & (featured["item_id"] == "I01")].sort_values("date")
    raw = toy_df[(toy_df["store_id"] == "S01")
                 & (toy_df["item_id"] == "I01")].sort_values("date")
    qty_by_date = raw.set_index("date")["qty_sold"]

    for _, row in g.iloc[20:40].iterrows():
        d = row["date"]
        prev7 = [qty_by_date[d - pd.Timedelta(days=k)] for k in range(1, 8)]
        incl7 = [qty_by_date[d - pd.Timedelta(days=k)] for k in range(0, 7)]
        m_prev, m_incl = np.mean(prev7), np.mean(incl7)
        # rollmean_7 must be built ONLY from the previous 7 days ...
        assert row["rollmean_7"] == pytest.approx(m_prev, rel=1e-9)
        # ... and must differ from a window that wrongly includes day t
        if m_prev != m_incl:
            assert row["rollmean_7"] != m_incl


def test_calendar_features(toy_df):
    featured, _ = build_features(toy_df)
    assert (featured["dow"] >= 0).all() and (featured["dow"] <= 6).all()
    assert (featured["month"] >= 1).all() and (featured["month"] <= 12).all()
    assert (featured["week_of_year"] >= 1).all()


def test_build_feature_row_matches_history():
    dates = pd.date_range("2025-01-01", periods=20, freq="D")
    history = pd.DataFrame({
        "date": dates,
        "qty_sold": np.arange(1, 21, dtype=float),
        "on_promo": 0,
        "discount_pct": 0,
    })
    target = dates[-1] + pd.Timedelta(days=1)
    row = build_feature_row(history, target, item_code=3, store_code=1)
    assert row.loc[0, "lag_1"] == 20
    assert row.loc[0, "lag_7"] == 14
    assert row.loc[0, "lag_14"] == 7
    assert row.loc[0, "rollmean_7"] == pytest.approx(np.mean([14, 15, 16, 17,
                                                              18, 19, 20]))
    assert row.loc[0, "item_code"] == 3


def test_build_feature_row_insufficient_history():
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    history = pd.DataFrame({"date": dates, "qty_sold": [1] * 5,
                            "on_promo": 0, "discount_pct": 0})
    with pytest.raises(ValueError, match="Insufficient history"):
        build_feature_row(history, dates[-1] + pd.Timedelta(days=1), 0, 0)
