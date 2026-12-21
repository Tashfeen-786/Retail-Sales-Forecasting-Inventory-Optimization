"""
Exploratory Data Analysis & business insights.

All functions operate on the cleaned dataset and return plain
dataframes/dictionaries so the results can be used both by the Streamlit
dashboard and by the automated Markdown reports.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config as C  # noqa: E402


def add_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Add revenue column (qty_sold x effective price of the day)."""
    df = df.copy()
    df["revenue"] = df["qty_sold"] * df["price"]
    return df


# --------------------------------------------------------------------------- #
# 1. Overall summary
# --------------------------------------------------------------------------- #
def overall_summary(df: pd.DataFrame) -> dict:
    df = add_revenue(df)
    n_days = max(df["date"].nunique(), 1)
    return {
        "total_units": int(df["qty_sold"].sum()),
        "total_revenue": float(df["revenue"].sum()),
        "avg_daily_sales_units": round(df["qty_sold"].sum() / n_days, 1),
        "avg_daily_revenue": round(df["revenue"].sum() / n_days, 1),
        "n_products": int(df["item_id"].nunique()),
        "n_stores": int(df["store_id"].nunique()),
        "n_categories": int(df["category"].nunique()),
        "n_rows": int(len(df)),
        "n_days": int(n_days),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "stockout_rate_pct": round(100 * (df["stockout_flag"] == 1).mean(), 2),
        "promo_share_pct": round(100 * (df["on_promo"] == 1).mean(), 2),
    }


# --------------------------------------------------------------------------- #
# 2. Product / category / store rankings
# --------------------------------------------------------------------------- #
def product_sales(df: pd.DataFrame) -> pd.DataFrame:
    df = add_revenue(df)
    out = (df.groupby(["item_id", "product_name", "category"], as_index=False)
             .agg(units_sold=("qty_sold", "sum"),
                  revenue=("revenue", "sum"),
                  avg_daily=("qty_sold", "mean"))
             .sort_values("units_sold", ascending=False))
    out["avg_daily"] = out["avg_daily"].round(1)
    return out.reset_index(drop=True)


def category_sales(df: pd.DataFrame) -> pd.DataFrame:
    df = add_revenue(df)
    out = (df.groupby("category", as_index=False)
             .agg(units_sold=("qty_sold", "sum"), revenue=("revenue", "sum"))
             .sort_values("revenue", ascending=False))
    out["revenue_share_pct"] = (100 * out["revenue"] / out["revenue"].sum()).round(1)
    return out.reset_index(drop=True)


def store_sales(df: pd.DataFrame) -> pd.DataFrame:
    df = add_revenue(df)
    out = (df.groupby(["store_id"], as_index=False)
             .agg(units_sold=("qty_sold", "sum"),
                  revenue=("revenue", "sum"),
                  avg_daily=("qty_sold", "mean"),
                  stockout_rate=("stockout_flag", "mean")))
    out["avg_daily"] = out["avg_daily"].round(1)
    out["stockout_rate_pct"] = (100 * out["stockout_rate"]).round(2)
    return out.drop(columns="stockout_rate").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Trends
# --------------------------------------------------------------------------- #
def daily_trend(df: pd.DataFrame) -> pd.DataFrame:
    df = add_revenue(df)
    out = (df.groupby("date", as_index=False)
             .agg(units=("qty_sold", "sum"), revenue=("revenue", "sum")))
    out["units_roll7"] = out["units"].rolling(7, min_periods=1).mean().round(1)
    return out


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    df = add_revenue(df)
    m = df.set_index("date").resample("ME")
    out = m.agg(units=("qty_sold", "sum"), revenue=("revenue", "sum")).reset_index()
    out["month_label"] = out["date"].dt.strftime("%b %Y")
    return out


# --------------------------------------------------------------------------- #
# 4. Promotion impact
# --------------------------------------------------------------------------- #
def promo_impact(df: pd.DataFrame) -> pd.DataFrame:
    """Average daily units: promotional vs non-promotional, overall & by category."""
    overall = (df.groupby("on_promo")["qty_sold"].mean()
                 .rename("avg_units").reset_index())
    overall["on_promo"] = overall["on_promo"].map({0: "No promotion",
                                                   1: "On promotion"})
    overall["scope"] = "All categories"

    by_cat = (df.groupby(["category", "on_promo"])["qty_sold"].mean()
                .rename("avg_units").reset_index())
    by_cat["on_promo"] = by_cat["on_promo"].map({0: "No promotion",
                                                 1: "On promotion"})
    by_cat = by_cat.rename(columns={"category": "scope"})

    lift_base = overall.set_index("on_promo")["avg_units"]
    lift_pct = round(
        100 * (lift_base.get("On promotion", np.nan)
               - lift_base.get("No promotion", np.nan))
        / max(lift_base.get("No promotion", np.nan), 1e-9), 1)

    return {
        "overall": overall,
        "by_category": by_cat,
        "promo_lift_pct": float(lift_pct),
    }


def discount_response(df: pd.DataFrame) -> pd.DataFrame:
    """Average units sold per discount bucket (promotional rows only)."""
    promo = df[df["on_promo"] == 1].copy()
    if promo.empty:
        return pd.DataFrame(columns=["discount_bucket", "avg_units", "rows"])
    promo["discount_bucket"] = (promo["discount_pct"] // 5 * 5).astype(int)
    out = (promo.groupby("discount_bucket", as_index=False)
                .agg(avg_units=("qty_sold", "mean"),
                     rows=("qty_sold", "size")))
    out["avg_units"] = out["avg_units"].round(1)
    return out


# --------------------------------------------------------------------------- #
# 5. Demand variability & intermittency
# --------------------------------------------------------------------------- #
def demand_variability(df: pd.DataFrame) -> pd.DataFrame:
    """Per-series demand statistics incl. zero-demand share (P0)."""
    out = (df.groupby(["store_id", "item_id", "product_name", "category"],
                      as_index=False)
             .agg(mean_daily=("qty_sold", "mean"),
                  std_daily=("qty_sold", "std"),
                  max_daily=("qty_sold", "max"),
                  zero_days=("qty_sold", lambda s: int((s == 0).sum())),
                  n_days=("qty_sold", "size")))
    out["cv"] = (out["std_daily"] / out["mean_daily"].replace(0, np.nan)).round(2)
    out["zero_share"] = (out["zero_days"] / out["n_days"]).round(3)
    out["demand_type"] = np.where(
        out["zero_share"] >= C.INTERMITTENT_P0_THRESHOLD, "Intermittent",
        np.where(out["cv"] >= 1.0, "Erratic", "Regular"))
    return out.sort_values("zero_share", ascending=False).reset_index(drop=True)


def intermittency_overview(variability: pd.DataFrame) -> dict:
    return {
        "n_series": int(len(variability)),
        "n_intermittent": int((variability["demand_type"] == "Intermittent").sum()),
        "n_erratic": int((variability["demand_type"] == "Erratic").sum()),
        "n_regular": int((variability["demand_type"] == "Regular").sum()),
        "avg_zero_share": round(float(variability["zero_share"].mean()), 3),
        "intermittent_items": sorted(
            variability.loc[variability["demand_type"] == "Intermittent",
                            "product_name"].unique().tolist()),
    }


# --------------------------------------------------------------------------- #
# 6. Business insights report
# --------------------------------------------------------------------------- #
def build_business_insights_report(
    df: pd.DataFrame,
    summary: dict,
    variability: pd.DataFrame,
    recommendations: pd.DataFrame | None,
    promo: dict,
) -> str:
    """Compose the Markdown business-insights report from computed numbers."""
    prod = product_sales(df)
    cat = category_sales(df)
    top = prod.iloc[0]
    bottom = prod[prod["units_sold"] > 0].iloc[-1]

    lines = [
        "# Business Insights Report",
        "",
        "> All figures are computed from the **synthetic (simulated)** retail "
        "dataset bundled with this project. They demonstrate the analytics "
        "workflow - they are not real company results.",
        "",
        "## 1. Overall performance",
        "",
        f"- **Total units sold:** {summary['total_units']:,}",
        f"- **Total revenue:** INR {summary['total_revenue']:,.0f}",
        f"- **Average daily sales:** {summary['avg_daily_sales_units']:,} units/day",
        f"- **Coverage:** {summary['n_products']} products x "
        f"{summary['n_stores']} stores x {summary['n_days']} days "
        f"({summary['date_min']} to {summary['date_max']})",
        f"- **Stock-out rate:** {summary['stockout_rate_pct']}% of store-days",
        f"- **Promotional coverage:** {summary['promo_share_pct']}% of rows "
        f"were on promotion",
        "",
        "## 2. Product insights",
        "",
        f"- **Best-selling product:** {top['product_name']} "
        f"({top['units_sold']:,} units, INR {top['revenue']:,.0f})",
        f"- **Lowest-selling product:** {bottom['product_name']} "
        f"({bottom['units_sold']:,} units)",
        f"- **Top category by revenue:** {cat.iloc[0]['category']} "
        f"({cat.iloc[0]['revenue_share_pct']}% of revenue)",
        f"- **Demand mix:** {int((variability['demand_type'] == 'Regular').sum())} "
        f"regular / "
        f"{int((variability['demand_type'] == 'Erratic').sum())} erratic / "
        f"{int((variability['demand_type'] == 'Intermittent').sum())} "
        f"intermittent store-product series",
        "",
        "## 3. Promotion insights",
        "",
        f"- Average uplift on promotion: **{promo['promo_lift_pct']}%** "
        f"more units/day vs non-promotional days",
        "- Discount buckets show a rising demand response with deeper "
        "discounts (see `images/graphs/promo_impact.png`)",
        "",
        "## 4. Inventory & replenishment insights",
        "",
    ]

    if recommendations is not None and len(recommendations):
        n_crit = int((recommendations["priority"] == "Critical").sum())
        n_high = int((recommendations["priority"] == "High").sum())
        n_over = int((recommendations["status"] == "Overstocked").sum())
        n_ok = int((recommendations["status"] == "Healthy").sum())
        order_value = float(recommendations["order_value"].sum())
        ss_units = float(recommendations["safety_stock"].sum())
        lines += [
            f"- **{n_crit}** store-product combinations are at **critical "
            f"stock-out risk** (on-hand < expected lead-time demand)",
            f"- **{n_high}** combinations are at/below the reorder point "
            f"(reorder now)",
            f"- **{n_over}** combinations are **overstocked** "
            f"(> {C.OVERSTOCK_DAYS_OF_COVER} days of cover)",
            f"- **{n_ok}** combinations are healthy - no action required",
            f"- Total recommended purchase value: **INR {order_value:,.0f}**",
            f"- Aggregate safety stock held across the assortment: "
            f"**{ss_units:,.0f} units**",
            "",
            "### How these numbers are produced",
            "",
            "1. Demand forecast (Random Forest / Croston) -> expected lead-time "
            "demand `mu_L`",
            "2. `Safety Stock = z x sigma_d x sqrt(lead time)`",
            "3. `Reorder Point = mu_L + Safety Stock`",
            "4. `EOQ = sqrt(2 x annual demand x ordering cost / annual holding "
            "cost)`",
            "5. `Order Qty = ceil(max(EOQ, ROP - on_hand))` only when stock "
            "falls below the reorder point",
            "",
        ]
    else:
        lines.append("- Inventory recommendations not available yet "
                     "(run `python main.py` first).")

    lines += [
        "## 5. Business value demonstrated",
        "",
        "- **Fewer stock-outs:** reorder points sized on forecasted lead-time "
        "demand + safety stock flag products before they run dry",
        "- **Lower holding cost:** EOQ caps order sizes so working capital is "
        "not tied up in excess stock",
        "- **Clear priorities:** critical / high / medium alerts let planners "
        "act on the biggest risks first",
        "- **Promotion planning:** measured promo lift supports discount "
        "decisions",
        "",
    ]
    return "\n".join(lines)


def write_business_insights_report(path: str | Path, content: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
