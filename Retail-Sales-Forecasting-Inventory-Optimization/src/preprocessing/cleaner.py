"""
Data validation, cleaning and quality reporting.

Every transformation is counted and explained - nothing is silently discarded.
The module produces:

  * validate_dataset(df)   -> column validation (used for CSV uploads)
  * clean_dataframe(df)    -> (cleaned_df, quality_report dict)
  * write_quality_report() -> human-readable Markdown report
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config as C  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Column validation (CSV upload)
# --------------------------------------------------------------------------- #
def validate_dataset(df: pd.DataFrame) -> dict:
    """Validate that an uploaded dataframe contains all required columns.

    Returns a dict: {"valid": bool, "errors": [...], "warnings": [...],
                     "missing_columns": [...], "extra_columns": [...]}
    """
    errors: list[str] = []
    warnings: list[str] = []

    missing = [c for c in C.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(
            "Missing required column(s): " + ", ".join(missing)
            + ". Expected columns: " + ", ".join(C.REQUIRED_COLUMNS)
        )

    if len(df) == 0:
        errors.append("The uploaded dataset contains no rows.")

    extra = [c for c in df.columns if c not in C.REQUIRED_COLUMNS]
    if extra:
        warnings.append(
            "Extra column(s) ignored: " + ", ".join(map(str, extra))
        )
    if len(df) > 0 and "date" in df.columns:
        parsed = pd.to_datetime(df["date"], errors="coerce")
        bad = int(parsed.isna().sum())
        if bad:
            errors.append(f"'date' column has {bad} unparseable value(s).")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "missing_columns": missing,
        "extra_columns": extra,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
    }


# --------------------------------------------------------------------------- #
# 2. Cleaning
# --------------------------------------------------------------------------- #
def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean a raw retail dataset.

    Steps performed (each one counted in the quality report):
      1. required-column check
      2. date conversion (invalid dates removed)
      3. numeric type coercion (non-numeric -> NaN)
      4. duplicate (store, item, date) records removed
      5. negative qty_sold removed (invalid)
      6. negative stock_on_hand clamped to 0
      7. missing values handled (promo/discount/flag -> 0, critical -> drop)
      8. category / product-name standardisation (trim + title case)
      9. stockout flag normalised to {0, 1} + inconsistency checks
     10. final sort by store, item, date
    """
    report: dict = {"steps": [], "warnings": []}
    df = df.copy()

    # -- 1. required columns ------------------------------------------------
    missing = [c for c in C.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required column(s): " + ", ".join(missing)
        )
    rows_in = len(df)
    report["rows_in"] = rows_in

    # keep only known columns (drop extras such as helper columns)
    df = df[C.REQUIRED_COLUMNS + [c for c in df.columns
                                  if c not in C.REQUIRED_COLUMNS]].copy()

    # -- 2. dates -----------------------------------------------------------
    before = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        df = df.dropna(subset=["date"])
    report["steps"].append({
        "step": "Date conversion",
        "action": "pd.to_datetime(errors='coerce'); unparseable dates removed",
        "affected_rows": bad_dates,
    })

    # -- 3. numeric coercion ------------------------------------------------
    coerced_counts = {}
    for col in C.NUMERIC_COLUMNS:
        before_col = df[col]
        df[col] = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(df[col].isna().sum() - before_col.isna().sum())
        if n_bad > 0:
            coerced_counts[col] = n_bad
    if coerced_counts:
        report["steps"].append({
            "step": "Numeric conversion",
            "action": "non-numeric values converted to NaN: "
                      + ", ".join(f"{k} x{v}" for k, v in coerced_counts.items()),
            "affected_rows": sum(coerced_counts.values()),
        })

    # -- 4. duplicates ------------------------------------------------------
    dup_mask = df.duplicated(subset=["store_id", "item_id", "date"], keep="first")
    n_dup = int(dup_mask.sum())
    if n_dup:
        df = df[~dup_mask]
    report["steps"].append({
        "step": "Duplicate records",
        "action": "duplicate (store_id, item_id, date) rows removed",
        "affected_rows": n_dup,
    })

    # -- 5. negative sales --------------------------------------------------
    neg_mask = df["qty_sold"] < 0
    n_neg = int(neg_mask.sum())
    if n_neg:
        df = df[~neg_mask]
    report["steps"].append({
        "step": "Negative sales validation",
        "action": "rows with negative qty_sold removed (invalid records)",
        "affected_rows": n_neg,
    })

    # -- 6. negative stock --------------------------------------------------
    neg_stock = int((df["stock_on_hand"] < 0).sum())
    if neg_stock:
        df["stock_on_hand"] = df["stock_on_hand"].clip(lower=0)
    report["steps"].append({
        "step": "Negative stock validation",
        "action": "negative stock_on_hand clamped to 0",
        "affected_rows": neg_stock,
    })

    # -- 7. missing values --------------------------------------------------
    n_missing_qty = int(df["qty_sold"].isna().sum())
    if n_missing_qty:
        df = df.dropna(subset=["qty_sold"])
    for col in ["on_promo", "discount_pct", "stockout_flag"]:
        n_fill = int(df[col].isna().sum())
        if n_fill:
            df[col] = df[col].fillna(0)
    critical_cols = ["price", "unit_cost", "ordering_cost", "holding_cost_rate",
                     "supplier_lead_time_days", "stock_on_hand"]
    n_critical = int(df[critical_cols].isna().any(axis=1).sum())
    if n_critical:
        df = df.dropna(subset=critical_cols)
    report["steps"].append({
        "step": "Missing values",
        "action": f"qty_sold NaN removed ({n_missing_qty}); promo/discount/flag "
                  f"filled with 0; rows missing critical supply columns dropped "
                  f"({n_critical})",
        "affected_rows": n_missing_qty + n_critical,
    })

    # -- 8. category standardisation ----------------------------------------
    def _std(text: str) -> str:
        return " ".join(str(text).strip().title().split())

    before_cat = df["category"].astype(str)
    df["category"] = df["category"].map(_std)
    df["product_name"] = df["product_name"].map(_std)
    df["store_id"] = df["store_id"].astype(str).str.strip()
    df["item_id"] = df["item_id"].astype(str).str.strip()
    n_cat = int((before_cat != df["category"]).sum())
    report["steps"].append({
        "step": "Category standardisation",
        "action": "category/product names trimmed, whitespace collapsed, title-cased",
        "affected_rows": n_cat,
    })

    # -- 9. stockout flag normalisation + consistency ------------------------
    invalid_flag = int((~df["stockout_flag"].isin([0, 1])).sum())
    if invalid_flag:
        df["stockout_flag"] = (df["stockout_flag"] > 0).astype(int)
    df["stockout_flag"] = df["stockout_flag"].astype(int)
    inconsistent = int(((df["stockout_flag"] == 1) & (df["qty_sold"] > 0)).sum())
    if inconsistent:
        report["warnings"].append(
            f"{inconsistent} row(s) show sales while stockout_flag=1 "
            f"(demand-censoring inconsistency) - rows kept and reported."
        )
    report["steps"].append({
        "step": "Stockout validation",
        "action": f"flag normalised to {{0,1}} ({invalid_flag} invalid values fixed); "
                  f"{inconsistent} censoring inconsistencies detected",
        "affected_rows": invalid_flag + inconsistent,
    })

    # -- 10. sort ------------------------------------------------------------
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    report["rows_out"] = len(df)
    report["rows_removed"] = rows_in - len(df)
    report["n_stores"] = int(df["store_id"].nunique())
    report["n_products"] = int(df["item_id"].nunique())
    report["n_categories"] = int(df["category"].nunique())
    report["date_min"] = str(df["date"].min().date())
    report["date_max"] = str(df["date"].max().date())
    report["n_stockout_days"] = int((df["stockout_flag"] == 1).sum())
    report["stockout_rate_pct"] = round(
        100 * report["n_stockout_days"] / max(len(df), 1), 2)
    return df, report


# --------------------------------------------------------------------------- #
# 3. Markdown quality report
# --------------------------------------------------------------------------- #
def write_quality_report(report: dict, path: str | Path) -> Path:
    """Write the data-quality summary as a Markdown file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Data Quality Report",
        "",
        "> Generated automatically by the cleaning pipeline. "
        "All data in this project is **synthetic** (simulated) unless an "
        "alternative CSV is uploaded by the user.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Rows before cleaning | {report['rows_in']:,} |",
        f"| Rows after cleaning | {report['rows_out']:,} |",
        f"| Rows removed | {report['rows_removed']:,} |",
        f"| Stores | {report['n_stores']} |",
        f"| Products | {report['n_products']} |",
        f"| Categories | {report['n_categories']} |",
        f"| Date range | {report['date_min']} to {report['date_max']} |",
        f"| Stock-out days | {report['n_stockout_days']:,} "
        f"({report['stockout_rate_pct']}%) |",
        "",
        "## Cleaning steps - what changed and why",
        "",
        "| # | Step | Action taken | Rows affected |",
        "|---|---|---|---|",
    ]
    for i, s in enumerate(report["steps"], 1):
        lines.append(f"| {i} | {s['step']} | {s['action']} | {s['affected_rows']:,} |")

    if report.get("warnings"):
        lines += ["", "## Warnings", ""]
        for w in report["warnings"]:
            lines.append(f"- {w}")

    lines += [
        "",
        "## Notes",
        "",
        "- Stock-out days keep `stockout_flag = 1`; on those days `qty_sold` is "
        "**censored** (sales are limited by stock, not by demand).",
        "- The forecasting model trains on non-stock-out rows only "
        "(`stockout_flag = 0`) so that censored demand does not bias the model.",
        "- No row is removed without being counted in the table above.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
