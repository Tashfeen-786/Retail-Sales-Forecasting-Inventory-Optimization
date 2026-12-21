"""
Central configuration for the Retail Sales Forecasting & Inventory Optimization System.

All paths, seeds and modelling constants live here so that every module
(pipeline, dashboard, tests) uses exactly the same settings.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FORECASTS_DIR = OUTPUTS_DIR / "forecasts"
REPORTS_DIR = OUTPUTS_DIR / "reports"

IMAGES_DIR = PROJECT_ROOT / "images"
SCREENSHOTS_DIR = IMAGES_DIR / "screenshots"
GRAPHS_DIR = IMAGES_DIR / "graphs"

# --------------------------------------------------------------------------- #
# Dataset files
# --------------------------------------------------------------------------- #
RAW_DATA_CSV = RAW_DIR / "retail_sales_synthetic.csv"
CLEAN_DATA_CSV = PROCESSED_DIR / "retail_sales_cleaned.csv"

# --------------------------------------------------------------------------- #
# Model / output artifacts
# --------------------------------------------------------------------------- #
MODEL_JOBLIB = MODELS_DIR / "rf_regressor.joblib"
FORECAST_CSV = FORECASTS_DIR / "forecast_next30.csv"
TEST_PREDICTIONS_CSV = FORECASTS_DIR / "test_predictions.csv"
INVENTORY_RECS_CSV = FORECASTS_DIR / "inventory_recommendations.csv"

MODEL_EVAL_CSV = REPORTS_DIR / "model_evaluation.csv"
MODEL_EVAL_REPORT_MD = REPORTS_DIR / "model_evaluation_report.md"
BUSINESS_INSIGHTS_MD = REPORTS_DIR / "business_insights_report.md"
DATA_QUALITY_MD = REPORTS_DIR / "data_quality_report.md"
DATA_QUALITY_JSON = REPORTS_DIR / "data_quality_report.json"
PIPELINE_SUMMARY_TXT = REPORTS_DIR / "pipeline_summary.txt"

# --------------------------------------------------------------------------- #
# Simulation settings (virtual retail environment)
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
DATA_START = "2025-01-01"
DATA_END = "2026-12-21"          # 720 days of history (~2 years)
N_STORES = 3

# --------------------------------------------------------------------------- #
# Modelling settings
# --------------------------------------------------------------------------- #
TEST_DAYS = 28                   # chronological hold-out window (last 4 weeks)
FORECAST_HORIZON = 30            # days of future forecast generated
DISPLAY_HORIZON = 14             # default horizon shown in the dashboard
LAGS = (1, 7, 14)
ROLLING_WINDOWS = (7, 14)
INTERMITTENT_P0_THRESHOLD = 0.40  # zero-demand share above this => Croston/SBA
CROSTON_ALPHA = 0.15
MASE_SEASONALITY = 7             # weekly seasonality for daily data

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# --------------------------------------------------------------------------- #
# Inventory settings
# --------------------------------------------------------------------------- #
DEFAULT_SERVICE_LEVEL = 0.95     # 95% service level  =>  z = 1.645
OVERSTOCK_DAYS_OF_COVER = 60     # days of cover above this flag as overstock
MIN_SERVICE_LEVEL = 0.80
MAX_SERVICE_LEVEL = 0.99
MAX_LEAD_TIME_DAYS = FORECAST_HORIZON  # lead-time slider cannot exceed forecast

# --------------------------------------------------------------------------- #
# Required dataset columns (used for CSV upload validation)
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS = [
    "date",
    "store_id",
    "item_id",
    "product_name",
    "category",
    "price",
    "qty_sold",
    "stock_on_hand",
    "stockout_flag",
    "on_promo",
    "discount_pct",
    "supplier_lead_time_days",
    "unit_cost",
    "ordering_cost",
    "holding_cost_rate",
]

NUMERIC_COLUMNS = [
    "price",
    "qty_sold",
    "stock_on_hand",
    "stockout_flag",
    "on_promo",
    "discount_pct",
    "supplier_lead_time_days",
    "unit_cost",
    "ordering_cost",
    "holding_cost_rate",
]

# --------------------------------------------------------------------------- #
# Application settings
# --------------------------------------------------------------------------- #
APP_TITLE = "Retail Sales Forecasting & Inventory Optimization System"

NAV_SECTIONS = [
    "Overview Dashboard",
    "Dataset Management",
    "Sales Analysis",
    "Demand Forecasting",
    "Inventory Optimization",
    "Reorder Alerts",
    "Reports & Exports",
    "Project Information",
]
