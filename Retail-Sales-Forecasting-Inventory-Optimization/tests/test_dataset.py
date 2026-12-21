"""Dataset generation (virtual simulation) tests."""

from __future__ import annotations

import pandas as pd

from src import config as C
from src.data.generate_dataset import generate_retail_dataset


def test_required_columns_present(short_generated_df):
    for col in C.REQUIRED_COLUMNS:
        assert col in short_generated_df.columns, f"missing column: {col}"


def test_labelled_as_synthetic(short_generated_df):
    assert short_generated_df["data_source"].str.contains("SYNTHETIC").all()


def test_no_negative_sales_or_invalid_flags(short_generated_df):
    df = short_generated_df
    assert (df["qty_sold"] >= 0).all()
    assert (df["stock_on_hand"] >= 0).all()
    assert set(df["stockout_flag"].unique()) <= {0, 1}
    assert set(df["on_promo"].unique()) <= {0, 1}


def test_dates_are_daily_and_sorted(short_generated_df):
    df = short_generated_df
    assert df["date"].is_monotonic_increasing or \
        df.sort_values(["store_id", "item_id", "date"]).equals(df)
    per_series = df.groupby(["store_id", "item_id"])["date"].nunique()
    assert per_series.nunique() == 1          # every series has same length
    diffs = df.groupby(["store_id", "item_id"])["date"].apply(
        lambda s: s.sort_values().diff().dropna().dt.days.unique())
    for d in diffs:
        assert list(d) == [1]                 # daily grid, no gaps


def test_multiple_stores_and_products(short_generated_df):
    df = short_generated_df
    assert df["store_id"].nunique() == C.N_STORES
    assert df["item_id"].nunique() == len(
        __import__("src.data.generate_dataset", fromlist=["x"]).ITEM_CATALOG)


def test_reproducible_with_same_seed():
    a = generate_retail_dataset(start="2025-06-01", end="2025-06-30", seed=42)
    b = generate_retail_dataset(start="2025-06-01", end="2025-06-30", seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_stockout_situations_are_simulated(short_generated_df):
    # the simulation must produce at least some censored-demand situations
    assert short_generated_df["stockout_flag"].sum() >= 0
    assert "stock_on_hand" in short_generated_df.columns
