# Retail Sales Forecasting & Inventory Optimization System

**An end-to-end data-science project that forecasts item-level retail demand with machine learning and converts those forecasts into optimal inventory replenishment decisions — safety stock, reorder points, EOQ and order quantities.**

> 📌 Built as portfolio/proof-of-work project using **synthetic (simulated) retail data** — it is not connected to any real retailer.

---

## 🎯 Problem Statement

Retailers lose money on **both sides of the inventory equation**:

- **Stock-outs** — empty shelves mean lost sales, angry customers and lost trust.
- **Overstock** — unsold inventory ties up working capital, incurs holding costs and risks markdowns/waste.

The root cause is usually the same: **purchasing decisions are made without a disciplined, data-driven view of future demand.** This system solves that by answering, for every product in every store:

1. How much will sell in the future? *(demand forecasting)*
2. How much stock do I have right now? *(inventory visibility)*
3. When should I reorder? *(reorder point)*
4. How much should I order? *(EOQ + safety stock)*
5. What should I act on first? *(prioritised alerts)*

## 🏭 Industry Relevance

Demand forecasting + inventory science is core machinery for supermarkets, e-commerce, grocery, fashion and electronics retailers and distribution/supply-chain operations (the same logic used conceptually in suites like SAP IBP or Blue Yonder). Typical business value:

| Benefit | How this project demonstrates it |
|---|---|
| Fewer stock-outs | Reorder points sized on **forecasted lead-time demand + safety stock** |
| Lower holding cost | **EOQ** caps order sizes so cash is not frozen in excess stock |
| Better working capital | Overstock detection (>60 days of cover) pauses unnecessary buying |
| Sharper promotion planning | Measured **promo lift (+28.3%** in the simulated data) |
| Prioritised action | Critical / High / Medium alerts rank all 84 store-product series |

## ✅ Main Implemented Features

- **Virtual retail simulation** — 3 stores × 28 products × 720 days (60,480 rows) with seasonality, weekly patterns, trends, promotions, stock replenishment, lead-time delays and genuine stock-outs (fixed seed → fully reproducible).
- **Data validation & cleaning** — duplicates, negative sales, bad dates, missing values, category standardisation, stock-out checks — every change counted and explained in a data-quality report.
- **Exploratory data analysis** — revenue/units KPIs, top & bottom products, category/store comparisons, daily & monthly trends, promo vs non-promo lift, demand variability and intermittent-demand detection.
- **Feature engineering** — lags (1/7/14), rolling means/std (7/14), calendar features, promotion/discount flags — built per store-product series with strict **no-future-leakage** rules.
- **Demand forecasting** — one global **Random Forest Regressor**, **seasonal-naive baseline** (lag 7), **Croston/SBA** for zero-heavy intermittent products, chronological 28-day hold-out, MAE/RMSE/MASE evaluation, recursive 30-day future forecasts.
- **Inventory optimisation** — lead-time demand, safety stock (`z × σ√L`), reorder point, EOQ and recommended order quantity with adjustable assumptions (stock, lead time, service level, unit cost, ordering cost, holding-cost rate) and fully documented formulas.
- **Reorder alerts** — stock-out-risk, low-stock and overstocked lists with priority badges and concrete recommended actions.
- **Interactive Streamlit dashboard** — 8 fully functional sections (Overview, Dataset Management, Sales Analysis, Forecasting, Inventory Optimization, Reorder Alerts, Reports & Exports, Project Information) with CSV upload + validation and one-click exports.
- **Automated proof generation** — 10 analytical graphs + **14 Playwright screenshots** (personal attribution redacted) of the running app, plus Markdown/CSV reports.
- **71 automated test cases are included** (pytest): 56 non-UI cases cover data, forecasting, inventory maths and exports; 15 Streamlit AppTest cases cover startup, navigation and dashboard outputs. The UI cases require the full Streamlit runtime.

## 🛠 Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Main language |
| Pandas / NumPy | Data cleaning & numerical computation |
| Scikit-learn | RandomForestRegressor (forecasting) |
| SciPy | Service-level z-scores (`norm.ppf`) |
| Matplotlib / Seaborn | Static analytical charts |
| Plotly | Interactive dashboard charts |
| Streamlit | Professional web application |
| Joblib | Model persistence |
| Pytest | Automated testing |
| Playwright | Automated application screenshots |

## 🏗 Architecture

```
Historical Retail Data ──► Data Validation ──► Data Cleaning ──► Exploratory Data Analysis
                                                                      │
        ┌─────────────────────────────────────────────────────────────┘
        ▼
Feature Engineering ──► Forecasting Model ──► Model Evaluation
 (lags/rolling/calendar)   │  Random Forest        │ MAE / RMSE / MASE
                           │  Croston/SBA (interm.) │ vs seasonal naive
                           ▼                        ▼
                    Demand Forecast ──► Inventory Optimization
                    (30 days ahead)         │  μL · Safety Stock · ROP · EOQ
                                            ▼
                                  Reorder Recommendations ──► Business Insights
                                            │
                          ┌─────────────────┴──────────────────┐
                          ▼                                    ▼
                 Interactive Dashboard                Exportable Reports
                 (Streamlit, 8 sections)              (CSV / Markdown)
```

**Module map**

| Module | Responsibility |
|---|---|
| `src/data/generate_dataset.py` | Virtual retail environment (synthetic data simulation) |
| `src/preprocessing/cleaner.py` | Validation, cleaning, data-quality reporting |
| `src/analytics/eda.py` | EDA statistics + business-insights report |
| `src/forecasting/features.py` | Leakage-safe feature engineering |
| `src/forecasting/model.py` | RF training, Croston/SBA, evaluation, recursive forecasts |
| `src/forecasting/metrics.py` | MAE / RMSE / MASE |
| `src/inventory/optimizer.py` | μL, safety stock, ROP, EOQ, order qty, status logic |
| `src/visualization/charts.py` | Static graphs (Seaborn) + interactive figures (Plotly) |
| `src/pipeline.py` | Orchestrates the full pipeline end-to-end |
| `app/streamlit_app.py` | The interactive application |
| `scripts/capture_screenshots.py` | Playwright screenshot automation |

## 📁 Folder Structure

```
Retail-Sales-Forecasting-Inventory-Optimization/
├── app/
│   └── streamlit_app.py            # interactive dashboard (8 sections)
├── src/
│   ├── config.py                   # paths + constants (single source of truth)
│   ├── pipeline.py                 # end-to-end pipeline orchestration
│   ├── data/generate_dataset.py    # synthetic data simulation
│   ├── preprocessing/cleaner.py    # validation & cleaning
│   ├── forecasting/                # features, model, metrics
│   ├── inventory/optimizer.py      # safety stock / ROP / EOQ / order qty
│   ├── analytics/eda.py            # EDA + business insights
│   └── visualization/charts.py     # all charts
├── data/
│   ├── raw/retail_sales_synthetic.csv
│   └── processed/retail_sales_cleaned.csv
├── models/rf_regressor.joblib      # trained model bundle
├── outputs/
│   ├── forecasts/                  # forecast + inventory recommendation CSVs
│   └── reports/                    # evaluation, insights, quality reports
├── images/
│   ├── screenshots/                # 14 real Playwright captures
│   └── graphs/                     # 10 analytical charts
├── tests/                          # pytest tests (71 parameterized test cases)
├── scripts/capture_screenshots.py  # screenshot automation
├── docs/                           # full documentation set
├── .streamlit/config.toml          # dashboard theme/config
├── main.py                         # pipeline runner
├── requirements.txt / requirements-dev.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation

### Windows (PowerShell)

```powershell
cd Retail-Sales-Forecasting-Inventory-Optimization
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import pandas, sklearn, streamlit; print('✅ install OK')"
```

### macOS / Linux

```bash
cd Retail-Sales-Forecasting-Inventory-Optimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import pandas, sklearn, streamlit; print('✅ install OK')"
```

## 🚀 How to Run

```bash
# 1. Build everything: synthetic dataset → cleaning → EDA → model → forecasts → reports
python main.py                 # (add --regenerate to re-simulate the data)

# 2. Launch the dashboard
streamlit run app/streamlit_app.py

# 3. Run the automated tests
pytest -q

# 4. (Optional) regenerate the automated screenshots
pip install -r requirements-dev.txt
python -m playwright install chromium
streamlit run app/streamlit_app.py --server.port 8501 &   # start app first
python scripts/capture_screenshots.py --port 8501
```

**Success looks like:** `python main.py` prints a pipeline summary, `pytest -q` executes all 71 test cases after dependencies are installed, the dashboard opens on the Overview Dashboard, and `images/screenshots/` contains 14 fresh captures.

## 📊 Dataset (Synthetic)

| Property | Value |
|---|---|
| Rows | 60,480 (3 stores × 28 products × 720 days) |
| Period | 2025-01-01 → 2026-12-21 |
| Columns | date, store_id, item_id, product_name, category, price, qty_sold, stock_on_hand, stockout_flag, on_promo, discount_pct, supplier_lead_time_days, unit_cost, ordering_cost, holding_cost_rate |
| Simulated effects | festive/summer seasonality, weekly patterns, trends, promo lift, Poisson + log-normal demand noise, replenishment with lead time, 10% supplier delays, censored stock-out days |
| Labelling | every row carries `data_source = "SYNTHETIC (simulated - not real company data)"` |
| Reproducibility | fixed `RANDOM_SEED = 42` |

You can also **upload your own CSV** in *Dataset Management* — it is validated against the required schema, cleaned, and becomes the active dataset for analysis.

## 📈 Results (real computed metrics, 28-day chronological hold-out)

| Method | MAE | RMSE | Mean MASE |
|---|---|---|---|
| **Hybrid (RF + Croston/SBA)** | **5.559** | **8.375** | **0.722** |
| Random Forest only | 5.564 | 8.375 | 0.727 |
| Seasonal naive baseline | 8.150 | – | 1.019 |

- **MASE 0.722 < 1** → the model beats the "same weekday last week" baseline by ~28%.
- 12 intermittent store-product series are handled by **Croston/SBA** instead of the RF.
- Inventory snapshot: **19 critical** stock-out risks · **4** reorder-now · **3** overstocked · **58** healthy — total recommended purchase value **₹18.4 L**.
- EDA highlights: 1,260,378 units sold · ₹25.47 Cr revenue · promo uplift **+28.3%** · stock-out rate 1.5%.

> All numbers come from the bundled synthetic dataset and are regenerated by `python main.py`. They demonstrate the workflow — they are not real company performance.

## 📸 Screenshots (automated, genuine captures)

All images are produced by `scripts/capture_screenshots.py` (Playwright) against the running app.

| | |
|---|---|
| ![Dashboard](images/screenshots/01_dashboard_overview.png) | ![Dataset preview](images/screenshots/02_dataset_preview.png) |
| **Overview Dashboard** | **Dataset preview** |
| ![Sales trend](images/screenshots/04_sales_trend.png) | ![Category analysis](images/screenshots/05_category_analysis.png) |
| **Sales trend analysis** | **Category-wise sales** |
| ![Forecasting](images/screenshots/07_forecasting_interface.png) | ![Actual vs predicted](images/screenshots/08_actual_vs_predicted.png) |
| **Forecasting interface** | **Actual vs predicted** |
| ![Inventory](images/screenshots/10_inventory_optimization.png) | ![Reorder alerts](images/screenshots/11_reorder_alerts.png) |
| **Inventory optimization** | **Reorder recommendations** |
| ![Low stock](images/screenshots/12_low_stock_alerts.png) | ![Reports](images/screenshots/13_reports_page.png) |
| **Low-stock alerts** | **Reports & exports** |

Additional analytical charts live in [`images/graphs/`](images/graphs/) — sales trend, monthly trend, category/product/store analysis, promo impact, demand variability, actual-vs-predicted, forecast horizon and inventory health.

## 🧮 Inventory Formulas Used

```
A. Lead-time demand     μL = Σ forecast over the lead-time days
B. Safety stock         SS = z × σd × √L          (σd = forecast-error std)
C. Reorder point        ROP = μL + SS
D. EOQ                  EOQ = √( (2 × D × K) / H ),  H = unit_cost × holding_cost_rate
E. Order quantity       Q = ⌈ max(EOQ, ROP − on-hand) ⌉   when on-hand < ROP, else 0

Status:  Stock-out risk (on-hand < μL) → Critical
         Low stock (on-hand < ROP)     → High
         Overstocked (>60 days cover)  → Medium
         Otherwise                     → Healthy
```

Every recommendation in the dashboard shows the exact assumptions and inputs used.

## 🚀 Render deployment

This repository includes `render.yaml` and `.python-version` for a Python 3.12.8
Streamlit web service. Render installs dependencies with `pip install -r
requirements.txt`, starts the dashboard on `0.0.0.0:$PORT`, and checks
`/_stcore/health`. The service is configured for the Singapore region and the
Free plan; Render may sleep after inactivity under Free-plan limits.

To deploy, connect this repository to Render and create a Blueprint from
`render.yaml`, or create a Python web service using the same commands.

## 🧪 Testing & Verification

```bash
pytest -q
# 71 test cases are defined across the suite
```

| Test file | Covers |
|---|---|
| `test_dataset.py` | schema, synthetic labelling, daily grid, reproducibility |
| `test_cleaning.py` | validation, duplicates, negatives, bad dates, fills, standardisation, report |
| `test_features.py` | feature correctness + **no future leakage** |
| `test_forecasting.py` | MAE/RMSE/MASE, seasonal naive, Croston, chronological split, recursive forecasts |
| `test_inventory.py` | z-scores, safety stock, ROP, EOQ (hand-computed), order-qty rules, invalid inputs |
| `test_exports.py` | forecast/inventory/eval CSVs, Markdown reports, saved graphs |
| `test_app.py` | Streamlit **AppTest**: app starts, all 8 sections load, neutral project information, KPIs, downloads |

The review environment used for this package check did not have Streamlit installed, so the 56 non-UI cases were executed successfully; the 15 UI cases are included but were not run in that environment. Install `requirements.txt` before running the complete suite.

## 🔁 Simulation Workflow (step by step)

1. `generate_retail_dataset()` simulates daily demand (seasonality, trends, promos, noise) for every store-product pair.
2. A virtual inventory loop depletes stock after each sale, places replenishment orders below a reorder threshold and delivers them after the supplier lead time (with occasional delays) → stock-outs and censored demand emerge naturally.
3. The raw CSV is validated & cleaned (`python main.py` step 2).
4. EDA quantifies trends, promo lift and intermittency.
5. Features are engineered per series; the RF is trained on the period before the last 28 days.
6. The model is evaluated on the hold-out vs the seasonal-naive baseline (MAE/RMSE/MASE).
7. A recursive 30-day forecast is produced for all 84 series.
8. The inventory engine converts forecasts into μL, safety stock, ROP, EOQ and order quantities.
9. Alerts, insights and reports are generated; the dashboard visualises everything.
10. Playwright captures proof screenshots of the running application.

## 📚 Documentation Set

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Architecture, data flow, module-by-module explanation |
| [docs/dataset_documentation.md](docs/dataset_documentation.md) | Schema, simulation design, upload validation |
| [docs/forecasting_methodology.md](docs/forecasting_methodology.md) | Features, RF, Croston, split, metrics |
| [docs/inventory_optimization_methodology.md](docs/inventory_optimization_methodology.md) | Full inventory maths + worked example |
| [docs/installation_and_execution.md](docs/installation_and_execution.md) | Install/run reference |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Common errors → reason → fix → prevention |
| [docs/screenshots_documentation.md](docs/screenshots_documentation.md) | Every screenshot/graph with descriptions |
| [docs/technology_stack.md](docs/technology_stack.md) | Why each tool was chosen |
| [docs/limitations_and_future_improvements.md](docs/limitations_and_future_improvements.md) | Honest limits + roadmap |
| [docs/simulation_workflow.md](docs/simulation_workflow.md) | Virtual simulation guide |
| [docs/github_publishing.md](docs/github_publishing.md) | Repo setup, commits, topics, proof-building plan |
| [docs/resume_linkedin_presentation.md](docs/resume_linkedin_presentation.md) | Resume bullets, LinkedIn, interview answers |

## 🔮 Future Improvements (proposed, not implemented)

- Multi-store hierarchical forecasting & store-cluster models
- Dedicated intermittent-demand models (TSB, ADIDA) and probabilistic forecasts
- Holiday/event/calendar regressors and promotion planning calendar
- Price-elasticity modelling
- Rolling-origin backtesting + forecast-drift monitoring
- Automated replenishment posting & ERP integration
- Real-time dashboard with live data feeds

*(See [docs/limitations_and_future_improvements.md](docs/limitations_and_future_improvements.md) for the implemented-vs-proposed split.)*

## 🎓 Learning Outcomes

- End-to-end ML pipeline design: data → features → model → evaluation → decision layer
- Time-series hygiene: chronological splits, leakage prevention, seasonal-naive baselines, MASE
- Intermittent-demand handling (Croston/SBA) and why trees fail on zero-heavy series
- Translating forecasts into operations: safety stock, ROP, EOQ, service levels
- Professional dashboard engineering, automated testing and proof-of-work generation

## ⚠️ Limitations

- All data is **synthetic**; metrics demonstrate the workflow, not production accuracy.
- Single 28-day hold-out (no rolling-origin backtest); no external regressors (holidays, weather, price).
- Future promotion calendar assumed empty in recursive forecasts.
- IID lead-time demand assumption for safety stock.

*Retail Sales Forecasting & Inventory Optimization System — synthetic-data teaching project. It uses no external APIs and is not connected to a real retailer.*


## Deployment on Render

This repository includes a Render Blueprint in [`render.yaml`](render.yaml). Use the Render dashboard to create a new Blueprint instance from the repository, or use the documented build/start commands in [`DEPLOYMENT.md`](DEPLOYMENT.md). The service uses Python 3.12.8, the Singapore region, and Streamlit health checks.
