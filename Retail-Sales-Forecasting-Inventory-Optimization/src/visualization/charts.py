"""
Charts: static analysis graphs (Matplotlib/Seaborn -> images/graphs/)
        and interactive figures (Plotly -> Streamlit dashboard).

Every chart has a proper title, axis labels with units and a legend where
multiple series are shown.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")  # headless-safe cache

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config as C  # noqa: E402
from src.analytics import eda  # noqa: E402

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "font.size": 10,
})

# shared colour palette
PALETTE = {
    "primary": "#2563EB",
    "green": "#16A34A",
    "red": "#DC2626",
    "amber": "#F59E0B",
    "violet": "#7C3AED",
    "grey": "#64748B",
}


# --------------------------------------------------------------------------- #
# Static charts (saved to images/graphs/)
# --------------------------------------------------------------------------- #
def chart_sales_trend(df: pd.DataFrame, out_dir: Path) -> Path:
    daily = eda.daily_trend(df)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(daily["date"], daily["units"], color=PALETTE["grey"],
            alpha=0.45, linewidth=1, label="Daily units sold")
    ax.plot(daily["date"], daily["units_roll7"], color=PALETTE["primary"],
            linewidth=2.2, label="7-day rolling average")
    ax.set_title("Sales Trend - Daily Units Sold (Synthetic Retail Data)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units sold per day")
    ax.legend(loc="upper left")
    ax.set_xlim(daily["date"].min(), daily["date"].max())
    fig.tight_layout()
    path = out_dir / "01_sales_trend.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_monthly_sales(df: pd.DataFrame, out_dir: Path) -> Path:
    monthly = eda.monthly_trend(df)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(monthly["date"], monthly["units"], width=24,
           color=PALETTE["primary"], label="Units sold")
    ax.plot(monthly["date"], monthly["units"], color=PALETTE["red"],
            marker="o", markersize=4, linewidth=1.6, label="Monthly total")
    ax.set_title("Monthly Sales Trend - Total Units Sold per Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Units sold")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    path = out_dir / "02_monthly_sales.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_category_analysis(df: pd.DataFrame, out_dir: Path) -> Path:
    cat = eda.category_sales(df).sort_values("revenue")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].barh(cat["category"], cat["units_sold"], color=PALETTE["primary"])
    axes[0].set_title("Units Sold by Category")
    axes[0].set_xlabel("Units sold")
    axes[0].set_ylabel("Category")

    axes[1].barh(cat["category"], cat["revenue"] / 1e6, color=PALETTE["violet"])
    axes[1].set_title("Revenue by Category")
    axes[1].set_xlabel("Revenue (INR millions)")

    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Category-wise Sales Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "03_category_analysis.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_product_analysis(df: pd.DataFrame, out_dir: Path) -> Path:
    prod = eda.product_sales(df).head(15).sort_values("units_sold")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = [PALETTE["green"] if v >= prod["units_sold"].median()
              else PALETTE["amber"] for v in prod["units_sold"]]
    ax.barh(prod["product_name"], prod["units_sold"], color=colors)
    ax.set_title("Top 15 Products by Units Sold")
    ax.set_xlabel("Units sold")
    ax.set_ylabel("Product")
    for y, v in enumerate(prod["units_sold"]):
        ax.text(v + prod["units_sold"].max() * 0.01, y, f"{v:,}",
                va="center", fontsize=8.5)
    ax.set_xlim(0, prod["units_sold"].max() * 1.12)
    fig.tight_layout()
    path = out_dir / "04_product_analysis.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_store_analysis(df: pd.DataFrame, out_dir: Path) -> Path:
    store = eda.store_sales(df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axes[0].bar(store["store_id"], store["units_sold"], color=PALETTE["primary"],
                width=0.55)
    axes[0].set_title("Units Sold by Store")
    axes[0].set_ylabel("Units sold")
    for i, v in enumerate(store["units_sold"]):
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(store["store_id"], store["stockout_rate_pct"],
                color=PALETTE["red"], width=0.55)
    axes[1].set_title("Stock-out Rate by Store")
    axes[1].set_ylabel("Stock-out days (%)")
    for i, v in enumerate(store["stockout_rate_pct"]):
        axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Store-wise Sales Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "05_store_analysis.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_promo_impact(df: pd.DataFrame, out_dir: Path) -> Path:
    promo = eda.promo_impact(df)
    by_cat = promo["by_category"]
    cats = sorted(by_cat["scope"].unique())
    no_promo = [by_cat[(by_cat["scope"] == c) &
                       (by_cat["on_promo"] == "No promotion")]["avg_units"].mean()
                for c in cats]
    on_promo = [by_cat[(by_cat["scope"] == c) &
                       (by_cat["on_promo"] == "On promotion")]["avg_units"].mean()
                for c in cats]

    x = np.arange(len(cats))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - width / 2, no_promo, width, label="No promotion",
                color=PALETTE["grey"])
    b2 = ax.bar(x + width / 2, on_promo, width, label="On promotion",
                color=PALETTE["green"])
    ax.set_xticks(x, cats, rotation=20, ha="right")
    ax.set_ylabel("Average units sold per day")
    ax.set_title(f"Promotional vs Non-Promotional Sales "
                 f"(overall uplift: +{promo['promo_lift_pct']}%)")
    ax.legend()
    ax.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    fig.tight_layout()
    path = out_dir / "06_promo_impact.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_demand_variability(variability: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].hist(variability["zero_share"], bins=20, color=PALETTE["primary"],
                 edgecolor="white")
    axes[0].axvline(C.INTERMITTENT_P0_THRESHOLD, color=PALETTE["red"],
                    linestyle="--", linewidth=1.8,
                    label=f"Intermittent threshold (P0 >= {C.INTERMITTENT_P0_THRESHOLD})")
    axes[0].set_title("Zero-Demand Share per Series")
    axes[0].set_xlabel("Zero-demand share (P0)")
    axes[0].set_ylabel("Number of store-product series")
    axes[0].legend(fontsize=8)

    cv = variability["cv"].dropna().clip(upper=3)
    axes[1].hist(cv, bins=20, color=PALETTE["violet"], edgecolor="white")
    axes[1].axvline(1.0, color=PALETTE["amber"], linestyle="--", linewidth=1.8,
                    label="Erratic threshold (CV = 1)")
    axes[1].set_title("Demand Variability (Coefficient of Variation)")
    axes[1].set_xlabel("CV = std / mean of daily demand")
    axes[1].set_ylabel("Number of store-product series")
    axes[1].legend(fontsize=8)

    fig.suptitle("Demand Variability & Intermittency Analysis",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "07_demand_variability.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_actual_vs_predicted(test_predictions: pd.DataFrame,
                              variability: pd.DataFrame,
                              out_dir: Path) -> Path:
    """Two panels: (a) test-period line for a representative series,
    (b) pooled scatter of predicted vs actual."""
    reg = variability[(variability["demand_type"] != "Intermittent")
                      & (variability["mean_daily"] > 5)]
    if reg.empty:
        reg = variability
    target = reg.iloc[len(reg) // 2]
    series = test_predictions[
        (test_predictions["store_id"] == target["store_id"])
        & (test_predictions["item_id"] == target["item_id"])
    ].sort_values("date")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    if len(series):
        axes[0].plot(series["date"], series["actual"], marker="o", markersize=3,
                     color=PALETTE["grey"], label="Actual demand")
        axes[0].plot(series["date"], series["pred_hybrid"], marker="s",
                     markersize=3, color=PALETTE["primary"], linewidth=1.8,
                     label="Model forecast")
        axes[0].set_title(f"Test Period: {target['product_name']} "
                          f"({target['store_id']})")
        axes[0].set_xlabel("Date")
        axes[0].set_ylabel("Units sold per day")
        axes[0].legend()
        fig.autofmt_xdate()

    a = test_predictions["actual"].values
    p = test_predictions["pred_hybrid"].values
    axes[1].scatter(p, a, s=12, alpha=0.35, color=PALETTE["primary"],
                    edgecolors="none")
    lim = max(float(a.max()), float(p.max())) * 1.05 + 1
    axes[1].plot([0, lim], [0, lim], "--", color=PALETTE["red"], linewidth=1.4,
                 label="Perfect prediction (y = x)")
    axes[1].set_title("Pooled: Predicted vs Actual (hold-out window)")
    axes[1].set_xlabel("Predicted units")
    axes[1].set_ylabel("Actual units")
    axes[1].legend()

    fig.suptitle("Model Evaluation - Actual vs Predicted",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "08_actual_vs_predicted.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_forecast_horizon(history: pd.DataFrame,
                           forecast: pd.DataFrame,
                           product_label: str,
                           out_dir: Path) -> Path:
    hist = history.tail(90)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(hist["date"], hist["qty_sold"], color=PALETTE["grey"],
            linewidth=1.4, label="Historical daily sales (last 90 days)")
    ax.plot(forecast["date"], forecast["forecast_qty"], color=PALETTE["primary"],
            marker="o", markersize=3.5, linewidth=2, label="Forecast")
    ax.axvline(hist["date"].max(), color=PALETTE["amber"], linestyle="--",
               label="Forecast origin")
    ax.fill_between(forecast["date"], 0, forecast["forecast_qty"],
                    color=PALETTE["primary"], alpha=0.12)
    ax.set_title(f"Future Demand Forecast - {product_label}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units per day")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    path = out_dir / "09_forecast_horizon.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_inventory_status(recommendations: pd.DataFrame, out_dir: Path) -> Path:
    order = ["Critical", "High", "Medium", "None"]
    labels = ["Stockout Risk\n(Critical)", "Low Stock\n(Reorder now)",
              "Overstocked\n(Medium)", "Healthy\n(No action)"]
    counts = [int((recommendations["priority"] == p).sum()) for p in order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = [PALETTE["red"], PALETTE["amber"], PALETTE["violet"], PALETTE["green"]]
    bars = axes[0].bar(labels, counts, color=colors, width=0.6)
    axes[0].bar_label(bars, fontsize=10)
    axes[0].set_title("Replenishment Status of All Store-Product Series")
    axes[0].set_ylabel("Number of series")
    axes[0].set_ylim(0, max(counts) * 1.18)

    cover = pd.to_numeric(recommendations["days_of_cover"], errors="coerce")
    cover = cover.replace([np.inf, -np.inf], np.nan).dropna().clip(upper=150)
    axes[1].hist(cover, bins=20, color=PALETTE["primary"], edgecolor="white")
    axes[1].axvline(C.OVERSTOCK_DAYS_OF_COVER, color=PALETTE["red"],
                    linestyle="--", linewidth=1.8,
                    label=f"Overstock threshold ({C.OVERSTOCK_DAYS_OF_COVER} days)")
    axes[1].set_title("Inventory Days-of-Cover Distribution")
    axes[1].set_xlabel("Days of cover (on-hand / avg daily forecast)")
    axes[1].set_ylabel("Number of series")
    axes[1].legend(fontsize=8)

    fig.suptitle("Inventory Health Overview", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "10_inventory_status.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def save_all_graphs(df, test_predictions, variability, forecast_df,
                    recommendations, out_dir: Path | None = None) -> list[Path]:
    """Generate every analytical graph from the actual project outputs."""
    out_dir = Path(out_dir or C.GRAPHS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = [
        chart_sales_trend(df, out_dir),
        chart_monthly_sales(df, out_dir),
        chart_category_analysis(df, out_dir),
        chart_product_analysis(df, out_dir),
        chart_store_analysis(df, out_dir),
        chart_promo_impact(df, out_dir),
        chart_demand_variability(variability, out_dir),
        chart_actual_vs_predicted(test_predictions, variability, out_dir),
        chart_inventory_status(recommendations, out_dir),
    ]

    # representative series for the forecast-horizon chart
    reg = variability[variability["demand_type"] == "Regular"]
    if reg.empty:
        reg = variability
    target = reg.iloc[len(reg) // 2]
    fc = forecast_df[(forecast_df["store_id"] == target["store_id"])
                     & (forecast_df["item_id"] == target["item_id"])].head(14)
    hist = df[(df["store_id"] == target["store_id"])
              & (df["item_id"] == target["item_id"])]
    saved.append(chart_forecast_horizon(
        hist, fc, f"{target['product_name']} ({target['store_id']})", out_dir))
    return saved


# --------------------------------------------------------------------------- #
# Plotly figures for the Streamlit dashboard
# --------------------------------------------------------------------------- #
def _base_layout(fig, title: str, x_title: str, y_title: str):
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_white",
        font=dict(family="Segoe UI, Roboto, sans-serif", size=13),
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left",
                    x=0),
        hovermode="x unified",
    )
    return fig


def fig_daily_trend(df: pd.DataFrame):
    import plotly.express as px

    daily = eda.daily_trend(df)
    fig = px.line(daily, x="date", y="units",
                  labels={"date": "Date", "units": "Units / day"},
                  title="Daily Units Sold")
    fig.add_scatter(x=daily["date"], y=daily["units_roll7"], mode="lines",
                    name="7-day rolling avg", line=dict(color=PALETTE["amber"], width=2))
    _base_layout(fig, "Daily Sales Trend (Units Sold)", "Date", "Units per day")
    fig.update_traces(hovertemplate="%{x|%d %b %Y}<br>%{y:.0f} units<extra></extra>")
    return fig


def fig_monthly_trend(df: pd.DataFrame):
    import plotly.express as px

    monthly = eda.monthly_trend(df)
    fig = px.bar(monthly, x="date", y="units",
                 labels={"date": "Month", "units": "Units sold"},
                 title="Monthly Units Sold")
    fig.add_scatter(x=monthly["date"], y=monthly["units"], mode="lines+markers",
                    name="Trend", line=dict(color=PALETTE["red"], width=2))
    _base_layout(fig, "Monthly Sales Trend", "Month", "Units sold")
    return fig


def fig_category(df: pd.DataFrame):
    import plotly.express as px

    cat = eda.category_sales(df)
    fig = px.bar(cat.sort_values("revenue"), x="revenue", y="category",
                 orientation="h", color="category",
                 labels={"revenue": "Revenue (INR)", "category": "Category"},
                 title="Revenue by Category")
    fig.update_layout(showlegend=False)
    _base_layout(fig, "Category-wise Revenue", "Revenue (INR)", "Category")
    return fig


def fig_top_products(df: pd.DataFrame, n: int = 12, bottom: bool = False):
    import plotly.express as px

    prod = eda.product_sales(df)
    if bottom:
        sel = prod[prod["units_sold"] > 0].nsmallest(n, "units_sold")
        title = f"Lowest-Selling Products (bottom {n})"
    else:
        sel = prod.head(n)
        title = f"Top {n} Products by Units Sold"
    sel = sel.sort_values("units_sold")
    fig = px.bar(sel, x="units_sold", y="product_name", orientation="h",
                 color="category",
                 labels={"units_sold": "Units sold", "product_name": "Product"},
                 title=title)
    _base_layout(fig, title, "Units sold", "Product")
    return fig


def fig_stores(df: pd.DataFrame):
    import plotly.express as px

    store = eda.store_sales(df)
    fig = px.bar(store, x="store_id", y="units_sold",
                 labels={"store_id": "Store", "units_sold": "Units sold"},
                 title="Units Sold by Store")
    _base_layout(fig, "Store-wise Sales", "Store", "Units sold")
    return fig


def fig_promo(df: pd.DataFrame):
    import plotly.express as px

    promo = eda.promo_impact(df)
    by_cat = promo["by_category"]
    fig = px.bar(by_cat, x="scope", y="avg_units", color="on_promo",
                 barmode="group",
                 labels={"scope": "Category", "avg_units": "Avg units / day",
                         "on_promo": "Promotion"},
                 title="Promotional vs Non-Promotional Sales")
    _base_layout(fig,
                 f"Promotion Impact (overall uplift +{promo['promo_lift_pct']}%)",
                 "Category", "Average units per day")
    return fig


def fig_history_forecast(history: pd.DataFrame, forecast: pd.DataFrame,
                         title: str, horizon_days: int | None = None):
    import plotly.graph_objects as go

    hist = history.tail(90)
    fc = forecast.head(horizon_days) if horizon_days else forecast
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["qty_sold"],
                             mode="lines", name="Historical sales",
                             line=dict(color=PALETTE["grey"], width=1.6)))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast_qty"],
                             mode="lines+markers", name="Forecast",
                             line=dict(color=PALETTE["primary"], width=2.4),
                             fill="tozeroy", fillcolor="rgba(37,99,235,0.12)"))
    # NOTE: add_vline(annotated) crashes with pandas Timestamps on
    # plotly>=6/pandas>=2 (sum() of timestamps) - draw the annotation
    # separately instead.
    fig.add_vline(x=hist["date"].max(), line_dash="dash",
                  line_color=PALETTE["amber"])
    fig.add_annotation(x=hist["date"].max(), y=1.0, yref="paper",
                       text="forecast origin", showarrow=False,
                       yanchor="bottom", xanchor="left",
                       font=dict(size=11, color="#B45309"))
    _base_layout(fig, title, "Date", "Units per day")
    return fig


def fig_actual_vs_predicted_line(series: pd.DataFrame, title: str):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series["date"], y=series["actual"],
                             mode="lines+markers", name="Actual",
                             line=dict(color=PALETTE["grey"], width=1.8)))
    fig.add_trace(go.Scatter(x=series["date"], y=series["pred_hybrid"],
                             mode="lines+markers", name="Predicted",
                             line=dict(color=PALETTE["primary"], width=2.2)))
    _base_layout(fig, title, "Date", "Units per day")
    return fig


def fig_actual_vs_predicted_scatter(pred_df: pd.DataFrame):
    import plotly.graph_objects as go

    a = pred_df["actual"].astype(float)
    p = pred_df["pred_hybrid"].astype(float)
    lim = max(a.max(), p.max()) * 1.05 + 1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p, y=a, mode="markers",
                             marker=dict(size=6, opacity=0.35,
                                         color=PALETTE["primary"]),
                             name="Hold-out predictions"))
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines",
                             name="Perfect prediction",
                             line=dict(color=PALETTE["red"], dash="dash")))
    _base_layout(fig, "Predicted vs Actual (28-day hold-out)",
                 "Predicted units", "Actual units")
    return fig


def fig_status_donut(recs: pd.DataFrame):
    import plotly.express as px

    labels = ["Stockout Risk", "Low Stock", "Overstocked", "Healthy"]
    values = [int((recs["status"] == s).sum()) for s in labels]
    fig = px.pie(names=labels, values=values, hole=0.55,
                 color=labels,
                 color_discrete_map={
                     "Stockout Risk": PALETTE["red"],
                     "Low Stock": PALETTE["amber"],
                     "Overstocked": PALETTE["violet"],
                     "Healthy": PALETTE["green"]})
    fig.update_layout(title="Inventory Status Mix")
    _base_layout(fig, "Inventory Status Mix", "", "")
    fig.update_layout(showlegend=True)
    return fig


def fig_days_cover(recs: pd.DataFrame):
    import plotly.express as px

    cover = pd.to_numeric(recs["days_of_cover"], errors="coerce")
    cover = cover.replace([np.inf, -np.inf], np.nan)
    tmp = recs.assign(days_of_cover=cover).dropna(subset=["days_of_cover"])
    tmp = tmp[tmp["days_of_cover"] <= 150]
    fig = px.histogram(tmp, x="days_of_cover", nbins=25,
                       labels={"days_of_cover": "Days of cover"},
                       color_discrete_sequence=[PALETTE["primary"]])
    fig.add_vline(x=C.OVERSTOCK_DAYS_OF_COVER, line_dash="dash",
                  line_color=PALETTE["red"],
                  annotation_text=f"overstock ({C.OVERSTOCK_DAYS_OF_COVER}d)",
                  annotation_position="top")
    _base_layout(fig, "Inventory Days-of-Cover Distribution",
                 "Days of cover", "Number of series")
    return fig
