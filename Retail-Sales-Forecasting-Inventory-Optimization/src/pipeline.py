"""
End-to-end pipeline: generate -> clean -> analyse -> forecast -> optimise.

Running this module (or `python main.py`) rebuilds every artifact the
dashboard and the reports need:

    data/raw/retail_sales_synthetic.csv        synthetic source data
    data/processed/retail_sales_cleaned.csv    cleaned data
    models/rf_regressor.joblib                trained model bundle
    outputs/forecasts/*.csv                    forecasts + inventory recs
    outputs/reports/*.md|csv                   evaluation & insights reports
    images/graphs/*.png                        analytical charts
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.analytics import eda  # noqa: E402
from src.data.generate_dataset import generate_retail_dataset  # noqa: E402
from src.forecasting import model as fc_model  # noqa: E402
from src.inventory.optimizer import build_recommendations  # noqa: E402
from src.preprocessing.cleaner import (  # noqa: E402
    clean_dataframe,
    write_quality_report,
)
from src.visualization import charts  # noqa: E402


def _step(n: int, total: int, msg: str) -> None:
    print(f"[{n}/{total}] {msg}", flush=True)


def artifacts_exist() -> bool:
    """True when every artifact the dashboard needs is already on disk."""
    required = [
        C.CLEAN_DATA_CSV, C.MODEL_JOBLIB, C.FORECAST_CSV,
        C.TEST_PREDICTIONS_CSV, C.INVENTORY_RECS_CSV, C.MODEL_EVAL_CSV,
        C.BUSINESS_INSIGHTS_MD, C.DATA_QUALITY_MD,
    ]
    return all(p.exists() for p in required)


def run_pipeline(regenerate: bool = False, seed: int = C.RANDOM_SEED,
                 save_graphs: bool = True, verbose: bool = True) -> dict:
    """Run the complete project pipeline and return all artifacts."""
    t0 = time.time()
    total = 7
    results: dict = {}

    # -- 1. dataset ---------------------------------------------------------
    _step(1, total, "Generating synthetic retail dataset (virtual simulation) ...")
    if regenerate or not C.RAW_DATA_CSV.exists():
        raw = generate_retail_dataset(save_path=C.RAW_DATA_CSV, seed=seed)
    else:
        raw = pd.read_csv(C.RAW_DATA_CSV, parse_dates=["date"])
    if verbose:
        print(f"      {len(raw):,} rows | {raw['store_id'].nunique()} stores | "
              f"{raw['item_id'].nunique()} products | "
              f"{raw['date'].nunique()} days (SYNTHETIC)")
    results["raw"] = raw

    # -- 2. validation + cleaning -------------------------------------------
    _step(2, total, "Validating and cleaning data ...")
    clean, quality = clean_dataframe(raw)
    C.CLEAN_DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(C.CLEAN_DATA_CSV, index=False)
    write_quality_report(quality, C.DATA_QUALITY_MD)
    import json
    with open(C.DATA_QUALITY_JSON, "w", encoding="utf-8") as fh:
        json.dump(quality, fh, indent=2, default=str)
    if verbose:
        print(f"      rows in: {quality['rows_in']:,} | out: "
              f"{quality['rows_out']:,} | removed: {quality['rows_removed']:,}")
    results["cleaned"] = clean
    results["quality"] = quality

    # -- 3. exploratory data analysis ---------------------------------------
    _step(3, total, "Running exploratory data analysis ...")
    summary = eda.overall_summary(clean)
    variability = eda.demand_variability(clean)
    promo = eda.promo_impact(clean)
    inter = eda.intermittency_overview(variability)
    results.update(summary=summary, variability=variability, promo=promo,
                   intermittency=inter)
    if verbose:
        print(f"      units: {summary['total_units']:,} | revenue: "
              f"INR {summary['total_revenue']:,.0f} | stock-out rate: "
              f"{summary['stockout_rate_pct']}% | intermittent series: "
              f"{inter['n_intermittent']}")

    # -- 4. feature engineering + model --------------------------------------
    _step(4, total, "Engineering features and training the forecasting model ...")
    train_out = fc_model.train_and_evaluate(clean)
    artifact = train_out["artifact"]
    fc_model.save_model(artifact, C.MODEL_JOBLIB)
    test_predictions = train_out["test_predictions"]
    per_series = train_out["per_series"]
    overall = artifact["metrics_overall"]
    test_predictions.to_csv(C.TEST_PREDICTIONS_CSV, index=False)
    per_series.to_csv(C.MODEL_EVAL_CSV, index=False)
    results.update(artifact=artifact, test_predictions=test_predictions,
                   per_series=per_series, model_overall=overall,
                   feature_info=train_out["feature_info"])
    if verbose:
        print(f"      split: train < {overall['split_date']} "
              f"({overall['n_train_rows']:,} rows) | hold-out "
              f"{overall['test_days']} days ({overall['n_test_rows']:,} rows)")
        print(f"      hybrid  MAE={overall['hybrid_mae']}  "
              f"RMSE={overall['hybrid_rmse']}  MASE={overall['hybrid_mase']}")
        print(f"      RF      MAE={overall['rf_mae']}  MASE={overall['rf_mase']}")
        print(f"      naive   MAE={overall['naive_mae']}  "
              f"MASE={overall['naive_mase']}")
        print(f"      intermittent series handled by Croston/SBA: "
              f"{overall['n_intermittent_series']}")

    _step(5, total, "Writing the model evaluation report ...")
    _write_evaluation_report(overall, per_series, train_out["warnings"],
                             path=C.MODEL_EVAL_REPORT_MD)

    # -- 5. future demand forecasts -----------------------------------------
    _step(6, total, f"Generating {C.FORECAST_HORIZON}-day demand forecasts ...")
    forecast_df = fc_model.generate_forecast_table(
        clean, artifact, horizon=C.FORECAST_HORIZON)
    forecast_df.to_csv(C.FORECAST_CSV, index=False)
    results["forecast_df"] = forecast_df
    if verbose:
        print(f"      {len(forecast_df):,} forecast rows -> {C.FORECAST_CSV}")

    # -- 6. inventory optimisation ------------------------------------------
    _step(7, total, "Building inventory recommendations ...")
    recs = build_recommendations(
        df=clean,
        forecast_df=forecast_df,
        residual_std_by_series=artifact["residual_std_by_series"],
        residual_std_global=artifact["residual_std_global"],
        service_level=C.DEFAULT_SERVICE_LEVEL,
    )
    recs.to_csv(C.INVENTORY_RECS_CSV, index=False)
    results["recommendations"] = recs

    # -- 7. insights + graphs ------------------------------------------------
    insights = eda.build_business_insights_report(
        clean, summary, variability, recs, promo)
    eda.write_business_insights_report(C.BUSINESS_INSIGHTS_MD, insights)
    results["business_insights"] = insights

    if save_graphs:
        if verbose:
            print("      saving analytical graphs -> images/graphs/")
        charts.save_all_graphs(clean, test_predictions, variability,
                               forecast_df, recs, C.GRAPHS_DIR)

    # -- summary -------------------------------------------------------------
    n_crit = int((recs["priority"] == "Critical").sum()) if len(recs) else 0
    n_high = int((recs["priority"] == "High").sum()) if len(recs) else 0
    n_over = int((recs["status"] == "Overstocked").sum()) if len(recs) else 0
    summary_txt = (
        "RETAIL SALES FORECASTING & INVENTORY OPTIMIZATION - PIPELINE SUMMARY\n"
        + "=" * 72 + "\n"
        + f"Rows cleaned              : {quality['rows_out']:,}\n"
        + f"Series modelled           : {overall['n_series']}\n"
        + f"Train / hold-out split    : {overall['split_date']} "
          f"({overall['test_days']} days hold-out)\n"
        + f"Hybrid MAE / RMSE / MASE  : {overall['hybrid_mae']} / "
          f"{overall['hybrid_rmse']} / {overall['hybrid_mase']}\n"
        + f"Seasonal-naive MAE / MASE : {overall['naive_mae']} / "
          f"{overall['naive_mase']}\n"
        + f"Forecast horizon           : {C.FORECAST_HORIZON} days "
          f"({len(forecast_df):,} rows)\n"
        + f"Reorder now (High)        : {n_high}\n"
        + f"Stock-out risk (Critical) : {n_crit}\n"
        + f"Overstocked series        : {n_over}\n"
        + f"Elapsed                   : {time.time() - t0:.1f}s\n"
        + "NOTE: all data is SYNTHETIC (simulated) - not real company data.\n"
    )
    C.PIPELINE_SUMMARY_TXT.write_text(summary_txt, encoding="utf-8")
    if verbose:
        print(summary_txt)
    results["summary_text"] = summary_txt
    return results


# --------------------------------------------------------------------------- #
def _write_evaluation_report(overall: dict, per_series: pd.DataFrame,
                             warnings: list[str],
                             path: Path | None = None) -> None:
    """Markdown model-evaluation report built from real computed metrics."""
    path = Path(path or C.MODEL_EVAL_REPORT_MD)
    by_cat = (per_series.groupby("category")
              .agg(n_series=("mae", "size"),
                   mae=("mae", "mean"),
                   mase=("mase", "mean"),
                   rf_mase=("rf_mase", "mean"),
                   naive_mae=("naive_mae", "mean"))
              .round(3).reset_index())

    worst = per_series.dropna(subset=["mase"]).nlargest(8, "mase")
    intermittent = per_series[per_series["intermittent"]]

    lines = [
        "# Model Evaluation Report",
        "",
        "> Generated by the training pipeline from the 28-day chronological "
        "hold-out window. All numbers below are real computed metrics on "
        "**synthetic** data - nothing is hand-written.",
        "",
        "## Setup",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Model | RandomForestRegressor "
        f"(n_estimators={C.RF_PARAMS['n_estimators']}, "
        f"max_depth={C.RF_PARAMS['max_depth']}) |",
        "| Baseline | Seasonal naive (same weekday, lag 7) |",
        "| Intermittent series | Croston/SBA (alpha="
        f"{C.CROSTON_ALPHA}) |",
        f"| Split | chronological - train before {overall['split_date']}, "
        f"hold-out {overall['test_days']} days |",
        f"| Train rows | {overall['n_train_rows']:,} |",
        f"| Test rows | {overall['n_test_rows']:,} |",
        f"| Series evaluated | {overall['n_series']} |",
        "",
        "## Overall results (hold-out window)",
        "",
        "| Method | MAE | RMSE | Mean MASE |",
        "|---|---|---|---|",
        f"| **Hybrid (RF + Croston)** | {overall['hybrid_mae']} | "
        f"{overall['hybrid_rmse']} | {overall['hybrid_mase']} |",
        f"| Random Forest only | {overall['rf_mae']} | {overall['rf_rmse']} | "
        f"{overall['rf_mase']} |",
        f"| Seasonal naive baseline | {overall['naive_mae']} | - | "
        f"{overall['naive_mase']} |",
        "",
        "**Reading the numbers:**",
        "",
        "- **MAE** = average absolute error in units/day.",
        "- **RMSE** = error with larger mistakes weighted more.",
        "- **MASE** compares against the seasonal-naive baseline: "
        "< 1 means the model beats \"same day last week\".",
        "",
        "## Results by category (mean across series)",
        "",
    ]
    lines.append("| Category | Series | MAE | MASE | RF MASE | Naive MAE |")
    lines.append("|---|---|---|---|---|---|")
    for _, r in by_cat.iterrows():
        lines.append(f"| {r['category']} | {int(r['n_series'])} | {r['mae']} | "
                     f"{r['mase']} | {r['rf_mase']} | {r['naive_mae']} |")

    lines += [
        "",
        f"## Intermittent-demand series ({len(intermittent)})",
        "",
        "Zero-heavy series are forecast with **Croston/SBA** instead of the "
        "Random Forest (tree models over-predict zeros):",
        "",
        "| Store | Product | Zero share (train) | Method | MAE | MASE |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in intermittent.iterrows():
        mase_txt = r["mase"] if np.isfinite(r["mase"]) else "n/a"
        lines.append(f"| {r['store_id']} | {r['product_name']} | "
                     f"{r['zero_share_train']} | {r['method']} | {r['mae']} | "
                     f"{mase_txt} |")

    lines += [
        "",
        "## Hardest series to forecast (highest MASE)",
        "",
        "| Store | Product | MAE | MASE | Method |",
        "|---|---|---|---|---|",
    ]
    for _, r in worst.iterrows():
        lines.append(f"| {r['store_id']} | {r['product_name']} | {r['mae']} | "
                     f"{r['mase']} | {r['method']} |")

    if warnings:
        lines += ["", "## Pipeline warnings", ""]
        lines += [f"- {w}" for w in warnings]

    lines += [
        "",
        "## Honest limitations",
        "",
        "- Metrics are measured on **synthetic** data generated by this "
        "project - they demonstrate the workflow, not production accuracy.",
        "- The hold-out is a single 28-day window; a production system would "
        "use rolling-origin backtests.",
        "- No external regressors (holidays, weather, price elasticity) are "
        "used.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
