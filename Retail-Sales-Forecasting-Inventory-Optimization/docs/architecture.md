# Project Architecture

**Retail Sales Forecasting & Inventory Optimization System**

---

## 1. High-level block diagram

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        VIRTUAL RETAIL ENVIRONMENT                       │
│   src/data/generate_dataset.py  (synthetic, seed=42, reproducible)       │
│   3 stores × 28 products × 720 days = 60,480 rows                       │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │  data/raw/retail_sales_synthetic.csv
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  DATA VALIDATION  ·  src/preprocessing/cleaner.py                       │
│  required columns · date parsing · numeric coercion · CSV upload checks  │
└───────────────────────────────┬──────────────────────────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  DATA CLEANING  ·  src/preprocessing/cleaner.py                         │
│  duplicates ✂ · negative sales ✂ · missing values ⚠ · category tidy ✂   │
│  stock-out flag normalisation · every change counted + explained         │
│  → data/processed/retail_sales_cleaned.csv                              │
│  → outputs/reports/data_quality_report.md / .json                       │
└──────────────┬───────────────────────────────────────┬───────────────────┘
               │                                       │
               ▼                                       ▼
┌──────────────────────────────────┐   ┌───────────────────────────────────┐
│  EXPLORATORY DATA ANALYSIS       │   │  FEATURE ENGINEERING              │
│  src/analytics/eda.py            │   │  src/forecasting/features.py      │
│  KPIs · trends · products ·      │   │  lag 1/7/14 · rollmean 7/14 ·     │
│  categories · stores · promo ·   │   │  rollstd 7/14 · dow/week/month ·  │
│  variability · intermittency     │   │  promo/discount · item/store code │
│  → business insights report      │   │  (per series, zero leakage)       │
└──────────────┬───────────────────┘   └────────────────┬──────────────────┘
               │                                        │
               │ graphs/*.png                           ▼
               │                    ┌───────────────────────────────────────┐
               │                    │  FORECASTING MODEL                   │
               │                    │  src/forecasting/model.py            │
               │                    │  · RandomForestRegressor (global)    │
               │                    │  · seasonal-naive baseline (lag 7)   │
               │                    │  · Croston/SBA (intermittent P0≥0.4) │
               │                    │  · chronological split (last 28 d)   │
               │                    │  · metrics: MAE / RMSE / MASE        │
               │                    │  → models/rf_regressor.joblib        │
               │                    │  → outputs/forecasts/test_predictions│
               │                    │  → outputs/reports/model_evaluation  │
               │                    └────────────────┬──────────────────────┘
               │                                     │ recursive 30-day
               │                                     ▼ forecasts
               │                    ┌───────────────────────────────────────┐
               │                    │  INVENTORY OPTIMIZATION              │
               │                    │  src/inventory/optimizer.py          │
               │                    │  μL · SS=z·σ√L · ROP=μL+SS · EOQ · Q │
               │                    │  status: Critical/High/Medium/None   │
               │                    │  → inventory_recommendations.csv     │
               │                    └────────────────┬──────────────────────┘
               │                                     │
               ▼                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  PRESENTATION LAYER                                                      │
│  app/streamlit_app.py  — 8 sections (overview, dataset, analysis,        │
│      forecasting, inventory, alerts, reports, project info)              │
│  images/screenshots/* — Playwright proof captures                        │
│  outputs/reports/*    — evaluation, insights, quality, summary           │
└──────────────────────────────────────────────────────────────────────────┘
```

## 2. Data flow — what moves between modules

| From → To | Artifact | Format |
|---|---|---|
| generator → cleaner | raw rows with `data_source=SYNTHETIC` | CSV (`data/raw/`) |
| cleaner → EDA / model | validated, deduplicated, typed rows | CSV (`data/processed/`) |
| EDA → insights report | KPIs, rankings, promo lift, intermittency | dict / DataFrame → MD |
| features → model | leakage-safe feature matrix `X`, target `y` | DataFrame |
| model → dashboard/reports | metrics, per-series predictions, model bundle | CSV + joblib |
| model → inventory | 30-day recursive forecast per series | CSV |
| inventory → dashboard/alerts | safety stock, ROP, EOQ, order qty, status | CSV |
| everything → user | charts, reports, downloads, interactive tables | PNG / MD / CSV |

## 3. Module-by-module explanation

### 3.1 `src/config.py`
Single source of truth: all paths, the random seed, split size (28 days), forecast horizon (30 days), feature windows, RF hyper-parameters, service level (95%), overstock threshold (60 days) and the required CSV columns. Changing one constant here re-parameterises the whole project consistently.

### 3.2 `src/data/generate_dataset.py` — virtual retail environment
Simulates daily business for every store-product pair:

- **demand** = base × store size × seasonality (festive/summer) × trend × day-of-week pattern × promo lift × log-normal noise, drawn from a Poisson;
- **inventory loop** = stock depletes by sales, a reorder is placed below a lead-time-buffered threshold, goods arrive after the supplier lead time (10% chance of a 2–7 day delay);
- **stock-outs** happen when potential demand exceeds stock — `qty_sold` is then censored and `stockout_flag = 1`;
- slow movers are ordered in bulk (75 days of cover) so realistic **over-stock** situations also occur.

### 3.3 `src/preprocessing/cleaner.py`
Two public functions: `validate_dataset()` (column/schema gate used for uploads) and `clean_dataframe()` (returns cleaned data **plus** a step-by-step quality report). Nothing is dropped silently — every step records how many rows it touched and why.

### 3.4 `src/analytics/eda.py`
Pure functions returning DataFrames/dictionaries so the same code feeds both the dashboard and the Markdown business-insights report (top/bottom products, category/store rankings, promo lift, P0 intermittency, CV variability).

### 3.5 `src/forecasting/`
- `features.py` — per-series lags/rolling/calendar features; rolling statistics use `shift(1)` so day *t* never sees day *t*; `build_feature_row()` reconstructs the same features for recursive forecasting.
- `model.py` — chronological train/test split, global RF training on uncensored rows, per-series evaluation, Croston/SBA for intermittent series, recursive multi-step forecasting, joblib persistence.
- `metrics.py` — MAE, RMSE and MASE scaled by the in-sample seasonal-naive error (m = 7).

### 3.6 `src/inventory/optimizer.py`
Implements formulas A–E (see README and `docs/inventory_optimization_methodology.md`) with strict input validation, status/priority classification, human-readable recommended actions and an `assumptions` dictionary that the dashboard prints under every recommendation.

### 3.7 `src/visualization/charts.py`
One module, two outputs: publication-quality Seaborn/Matplotlib PNGs (`images/graphs/`) produced by the pipeline, and Plotly figures used interactively by the dashboard.

### 3.8 `src/pipeline.py` + `main.py`
`run_pipeline()` executes the seven stages in order, writes every artifact and a one-page `pipeline_summary.txt`. `main.py` is a thin CLI (`--regenerate`, `--seed`, `--no-graphs`). The Streamlit app calls the same function automatically if artifacts are missing, so a fresh clone always boots.

### 3.9 `app/streamlit_app.py`
Sidebar-routed pages, cached data loaders (`st.cache_data` / `st.cache_resource`), CSV upload with schema validation, live inventory calculator, styled alert tables and download buttons for every report. The interface ends with a neutral project-title footer and displays no personal attribution.

### 3.10 `scripts/capture_screenshots.py`
Playwright drives the real running dashboard: navigates each sidebar section, opens tabs, scrolls to HTML anchors and saves genuine PNGs to `images/screenshots/`. Viewport height is measured from Streamlit's `stMain` container so full pages are captured, not just the first screen.

## 4. Design principles

1. **Modularity** — data processing, modelling, inventory maths, visualisation and UI never mix.
2. **Reproducibility** — fixed seed, config-driven constants, deterministic pipeline.
3. **Honesty** — synthetic-data labels everywhere, real metrics only, baseline comparisons, documented limitations.
4. **Gracefulness** — short series, missing artifacts and invalid uploads produce clear messages, not crashes.
5. **Proof of work** — tests, reports, graphs and screenshots are generated by code, not hand-made.
