# Installation & Execution Instructions

## 1. Requirements

| Requirement | Version |
|---|---|
| Python | 3.10+ (project developed on 3.12; works on 3.13) |
| OS | Windows / macOS / Linux |
| Disk | ~150 MB for dependencies + ~70 MB for artifacts |
| GPU / internet / paid APIs | **none required** |

## 2. Installation

### Windows (PowerShell)

```powershell
cd Retail-Sales-Forecasting-Inventory-Optimization
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import pandas, numpy, sklearn, scipy, matplotlib, seaborn, plotly, streamlit, joblib, pytest; print('install OK')"
```

> If `python` is not found, use `py -m venv .venv` and `.venv\Scripts\activate`.

### macOS / Linux

```bash
cd Retail-Sales-Forecasting-Inventory-Optimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import pandas, numpy, sklearn, scipy, matplotlib, seaborn, plotly, streamlit, joblib, pytest; print('install OK')"
```

### Optional (screenshots only)

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
```

## 3. Execution

### Step 1 — build the project outputs

```bash
python main.py
```

Options:

| Flag | Effect |
|---|---|
| *(none)* | full pipeline using the bundled simulation seed |
| `--regenerate` | re-simulate the raw dataset first |
| `--seed 7` | use a different simulation seed |
| `--no-graphs` | skip static chart generation (faster) |

Expected console output (abbreviated):

```
========================================================================
Retail Sales Forecasting & Inventory Optimization System
========================================================================
[1/7] Generating synthetic retail dataset (virtual simulation) ...
      60,480 rows | 3 stores | 28 products | 720 days (SYNTHETIC)
[2/7] Validating and cleaning data ...
      rows in: 60,480 | out: 60,480 | removed: 0
[3/7] Running exploratory data analysis ...
      units: 1,260,378 | revenue: INR 254,747,172 | stock-out rate: 1.5%
[4/7] Engineering features and training the forecasting model ...
      hybrid  MAE=5.559  RMSE=8.375  MASE=0.722
      naive   MAE=8.15   MASE=1.019
[6/7] Generating 30-day demand forecasts ...
[7/7] Building inventory recommendations ...
...
Next step:  streamlit run app/streamlit_app.py
```

Runtime ≈ 2–3 minutes (dominated by Random Forest training).

### Step 2 — launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

Open the printed URL (default `http://localhost:8501`). If artifacts are missing, the app runs the pipeline automatically on first load.

### Step 3 — run the tests

```bash
pytest -q
# 71 test cases are defined, including the Streamlit AppTest cases
```

The Streamlit AppTest cases require the full dependencies from `requirements.txt`. In the packaging review environment, 56 non-UI cases passed; the UI cases were not executed there because Streamlit was not installed.

### Step 4 (optional) — regenerate screenshots

```bash
streamlit run app/streamlit_app.py --server.port 8501   # terminal 1
python scripts/capture_screenshots.py --port 8501       # terminal 2
```

## 4. Output files produced

| Path | Contents |
|---|---|
| `data/raw/retail_sales_synthetic.csv` | simulated source data (8.4 MB) |
| `data/processed/retail_sales_cleaned.csv` | cleaned training data |
| `models/rf_regressor.joblib` | model bundle (RF + metadata + metrics) |
| `outputs/forecasts/forecast_next30.csv` | 30-day forecast, 84 series |
| `outputs/forecasts/test_predictions.csv` | actual vs RF/hybrid/naive |
| `outputs/forecasts/inventory_recommendations.csv` | SS/ROP/EOQ/Q + status |
| `outputs/reports/model_evaluation_report.md` | full evaluation write-up |
| `outputs/reports/model_evaluation.csv` | per-series metrics |
| `outputs/reports/business_insights_report.md` | auto-generated insights |
| `outputs/reports/data_quality_report.md/.json` | cleaning audit trail |
| `outputs/reports/pipeline_summary.txt` | one-page run summary |
| `images/graphs/*.png` | 10 analytical charts |
| `images/screenshots/*.png` | 14 app captures (after step 4) |

## 5. What success looks like

- `python main.py` → `Next step: streamlit run app/streamlit_app.py`
- `pytest -q` → all 71 test cases execute when the full dependencies are installed
- Dashboard opens on **Overview Dashboard** with revenue ₹25.47 Cr, 1,260,378 units, inventory status 19/4/3/58
- All 8 navigation sections render charts/tables without errors
- Reports & Exports page offers 8 working download buttons

## 6. Resetting the project

```bash
# delete generated artifacts and rebuild from scratch
rm -rf data/processed/* outputs/* images/graphs/* models/*.joblib
python main.py --regenerate
```

The raw simulation itself is regenerated with `--regenerate` (same seed ⇒ identical data unless the seed changes).


## Render deployment

The project includes a Render Blueprint in `render.yaml` and pins Python to
3.12.8 using `.python-version`. For a Render web service, use:

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`
- Health check: `/_stcore/health`
- Region / plan: Singapore / Free

The service must listen on `0.0.0.0` and Render's `$PORT`.
