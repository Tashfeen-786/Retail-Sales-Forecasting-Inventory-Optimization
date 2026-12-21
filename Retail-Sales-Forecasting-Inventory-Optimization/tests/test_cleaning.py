"""Data validation & cleaning tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src import config as C
from src.preprocessing.cleaner import (
    clean_dataframe,
    validate_dataset,
    write_quality_report,
)


def _good_frame(n: int = 5) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "date": dates,
        "store_id": ["S01"] * n,
        "item_id": ["I01"] * n,
        "product_name": ["Test Product"] * n,
        "category": ["grocery"] * n,
        "price": [100.0] * n,
        "qty_sold": [10] * n,
        "stock_on_hand": [50] * n,
        "stockout_flag": [0] * n,
        "on_promo": [0] * n,
        "discount_pct": [0] * n,
        "supplier_lead_time_days": [5] * n,
        "unit_cost": [70.0] * n,
        "ordering_cost": [500.0] * n,
        "holding_cost_rate": [0.22] * n,
    })


# --------------------------------------------------------------------------- #
def test_validate_detects_missing_columns():
    df = _good_frame().drop(columns=["qty_sold", "unit_cost"])
    result = validate_dataset(df)
    assert not result["valid"]
    assert "qty_sold" in result["missing_columns"]
    assert "unit_cost" in result["missing_columns"]
    assert any("Missing required column" in e for e in result["errors"])


def test_validate_accepts_good_frame():
    result = validate_dataset(_good_frame())
    assert result["valid"]
    assert result["errors"] == []


def test_validate_flags_unparseable_dates():
    df = _good_frame()
    df["date"] = df["date"].astype(object)
    df.loc[0, "date"] = "not-a-date"
    result = validate_dataset(df)
    assert not result["valid"]


def test_clean_removes_duplicates_negatives_and_bad_dates():
    df = _good_frame(n=4)
    df["date"] = df["date"].astype(object)          # allow bad-string test
    # duplicate row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    # negative sales
    df.loc[1, "qty_sold"] = -5
    # unparseable date
    df.loc[2, "date"] = "31/99/2025"
    # negative stock
    df.loc[3, "stock_on_hand"] = -10

    cleaned, report = clean_dataframe(df)
    assert report["rows_in"] == 5
    # -1 duplicate, -1 bad date, -1 negative qty  =>  2 rows remain
    assert report["rows_out"] == 2
    assert (cleaned["qty_sold"] >= 0).all()
    assert (cleaned["stock_on_hand"] >= 0).all()
    assert not cleaned.duplicated(["store_id", "item_id", "date"]).any()
    steps = {s["step"]: s["affected_rows"] for s in report["steps"]}
    assert steps["Duplicate records"] == 1
    assert steps["Negative sales validation"] == 1
    assert steps["Date conversion"] == 1


def test_clean_fills_missing_promo_and_flags():
    df = _good_frame(n=3)
    df.loc[0, "on_promo"] = None
    df.loc[1, "discount_pct"] = None
    df.loc[2, "stockout_flag"] = None
    cleaned, report = clean_dataframe(df)
    assert cleaned["on_promo"].notna().all()
    assert cleaned["discount_pct"].notna().all()
    assert set(cleaned["stockout_flag"].unique()) <= {0, 1}


def test_clean_standardises_categories():
    df = _good_frame(n=3)
    df["category"] = ["  grocery ", "PERSONAL CARE", "personal   care"]
    cleaned, _ = clean_dataframe(df)
    assert cleaned["category"].tolist() == ["Grocery", "Personal Care",
                                            "Personal Care"]


def test_clean_raises_without_required_columns():
    df = _good_frame().drop(columns=["date"])
    with pytest.raises(ValueError, match="missing required column"):
        clean_dataframe(df)


def test_quality_report_written(tmp_path):
    _, report = clean_dataframe(_good_frame())
    path = write_quality_report(report, tmp_path / "q.md")
    text = path.read_text(encoding="utf-8")
    assert "Data Quality Report" in text
    assert "Rows before cleaning" in text


def test_cleaning_keeps_all_valid_rows(short_generated_df):
    cleaned, report = clean_dataframe(short_generated_df)
    assert report["rows_removed"] == 0
    assert len(cleaned) == len(short_generated_df)
