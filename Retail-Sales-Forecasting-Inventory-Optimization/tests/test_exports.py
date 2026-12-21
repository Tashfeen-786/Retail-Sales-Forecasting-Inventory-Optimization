"""Export tests: reports, CSV outputs and download-ready artifacts."""

from __future__ import annotations

import pandas as pd
import pytest

from src import config as C
from src.analytics.eda import (
    build_business_insights_report,
    overall_summary,
    write_business_insights_report,
)
from src.pipeline import _write_evaluation_report
from src.preprocessing.cleaner import write_quality_report


def _require(*paths):
    missing = [p for p in paths if not p.exists()]
    if missing:
        pytest.skip("pipeline artifacts not built yet - run `python main.py` "
                    f"(missing: {', '.join(str(m) for p in missing for m in [p])})")


# --------------------------------------------------------------------------- #
# Generated pipeline exports (must exist in the finished project)
# --------------------------------------------------------------------------- #
def test_forecast_csv_export():
    _require(C.FORECAST_CSV)
    fc = pd.read_csv(C.FORECAST_CSV, parse_dates=["date"])
    assert {"date", "store_id", "item_id", "product_name", "forecast_qty",
            "method"}.issubset(fc.columns)
    assert (fc["forecast_qty"] >= 0).all()
    assert fc["date"].max() > pd.Timestamp(C.DATA_END)


def test_inventory_recommendations_export():
    _require(C.INVENTORY_RECS_CSV)
    recs = pd.read_csv(C.INVENTORY_RECS_CSV)
    for col in ["safety_stock", "reorder_point", "eoq", "order_qty",
                "status", "priority", "action"]:
        assert col in recs.columns
    assert (recs["order_qty"] >= 0).all()
    assert (recs["safety_stock"] >= 0).all()
    assert (recs["reorder_point"] >= recs["safety_stock"]).all()


def test_test_predictions_export():
    _require(C.TEST_PREDICTIONS_CSV)
    tp = pd.read_csv(C.TEST_PREDICTIONS_CSV, parse_dates=["date"])
    assert {"date", "actual", "pred_rf", "pred_hybrid", "pred_naive"} \
        .issubset(tp.columns)
    assert (tp["pred_hybrid"] >= 0).all()


def test_model_evaluation_reports_exist():
    _require(C.MODEL_EVAL_REPORT_MD, C.MODEL_EVAL_CSV, C.BUSINESS_INSIGHTS_MD,
             C.DATA_QUALITY_MD, C.PIPELINE_SUMMARY_TXT)
    assert "Model Evaluation Report" in \
        C.MODEL_EVAL_REPORT_MD.read_text(encoding="utf-8")
    assert "Business Insights Report" in \
        C.BUSINESS_INSIGHTS_MD.read_text(encoding="utf-8")
    assert "Data Quality Report" in C.DATA_QUALITY_MD.read_text(encoding="utf-8")
    per = pd.read_csv(C.MODEL_EVAL_CSV)
    assert {"mae", "rmse", "mase", "method"}.issubset(per.columns)


def test_cleaned_dataset_export():
    _require(C.CLEAN_DATA_CSV)
    df = pd.read_csv(C.CLEAN_DATA_CSV, parse_dates=["date"])
    assert len(df) > 50_000
    assert df["qty_sold"].ge(0).all()
    assert not df.duplicated(["store_id", "item_id", "date"]).any()


def test_saved_graphs_exist():
    graphs = list(C.GRAPHS_DIR.glob("*.png")) if C.GRAPHS_DIR.exists() else []
    assert len(graphs) >= 8, "expected analytical graphs in images/graphs/"
    for g in graphs:
        assert g.stat().st_size > 10_000, f"{g.name} looks empty"


# --------------------------------------------------------------------------- #
# Report writers (path-parameterised, safe for unit tests)
# --------------------------------------------------------------------------- #
def test_quality_report_writer(tmp_path, toy_df):
    from src.preprocessing.cleaner import clean_dataframe
    _, rep = clean_dataframe(toy_df)
    p = write_quality_report(rep, tmp_path / "dq.md")
    assert p.exists() and "Data Quality Report" in p.read_text(encoding="utf-8")


def test_business_insights_writer(tmp_path, toy_df):
    summary = overall_summary(toy_df)
    from src.analytics.eda import demand_variability, promo_impact
    var = demand_variability(toy_df)
    promo = promo_impact(toy_df)
    report = build_business_insights_report(toy_df, summary, var, None, promo)
    p = write_business_insights_report(tmp_path / "bi.md", report)
    text = p.read_text(encoding="utf-8")
    assert "Business Insights Report" in text
    assert f"{summary['total_units']:,}" in text


def test_model_evaluation_report_writer(tmp_path):
    overall = {"split_date": "2025-06-01", "test_days": 28,
               "n_train_rows": 100, "n_test_rows": 50, "n_series": 2,
               "n_intermittent_series": 1, "hybrid_mae": 1.0,
               "hybrid_rmse": 1.5, "hybrid_mase": 0.8, "rf_mae": 1.1,
               "rf_rmse": 1.6, "rf_mase": 0.9, "naive_mae": 2.0,
               "naive_mase": 1.4}
    per = pd.DataFrame([
        {"store_id": "S01", "item_id": "I01", "product_name": "A",
         "category": "Grocery", "method": "Random Forest",
         "intermittent": False, "zero_share_train": 0.0, "n_test_rows": 28,
         "mae": 1.0, "rmse": 1.4, "mase": 0.8, "rf_mae": 1.0, "rf_mase": 0.8,
         "naive_mae": 2.0, "naive_mase": 1.4, "residual_std": 1.2},
        {"store_id": "S01", "item_id": "I02", "product_name": "B",
         "category": "Snacks", "method": "Croston/SBA",
         "intermittent": True, "zero_share_train": 0.7, "n_test_rows": 28,
         "mae": 0.5, "rmse": 0.9, "mase": float("nan"), "rf_mae": 0.6,
         "rf_mase": float("nan"), "naive_mae": 0.9, "naive_mase": 1.1,
         "residual_std": 0.4},
    ])
    out = tmp_path / "eval.md"
    _write_evaluation_report(overall, per, warnings=["demo warning"], path=out)
    text = out.read_text(encoding="utf-8")
    assert "Model Evaluation Report" in text
    assert "Croston/SBA" in text
    assert "demo warning" in text
