# GitHub Publishing Guide

Step-by-step instructions to publish this project as strong proof-of-work.

---

## 1. Repository identity

| Field | Value |
|---|---|
| **Repository name** | `Retail-Sales-Forecasting-Inventory-Optimization` |
| **Description** | End-to-end retail demand forecasting (Random Forest + Croston/SBA) and inventory optimization (safety stock, reorder point, EOQ) with a Streamlit dashboard, synthetic data simulation, tests and automated screenshots. |
| **Visibility** | Public (portfolio project) |
| **Topics / tags** | `data-science` `machine-learning` `time-series` `demand-forecasting` `inventory-optimization` `random-forest` `retail-analytics` `supply-chain` `streamlit` `python` `eda` `croston` `eoq` `reorder-point` `scikit-learn` |
| **About (short)** | Forecast retail demand → optimize inventory → avoid stock-outs & overstock. Python · scikit-learn · Streamlit. |

## 2. Files to include / exclude

**Include:** `app/ src/ data/ models/ outputs/ images/ tests/ docs/ scripts/ README.md requirements.txt requirements-dev.txt .gitignore .streamlit/ main.py`

**Exclude (already in `.gitignore`):** `__pycache__/`, venvs, `.pytest_cache/`, `.env`, `secrets.toml`, OS/editor junk, logs.

**Model artifact note:** `models/rf_regressor.joblib` is ≈50 MB (real trained model, under GitHub's 100 MB limit). Recommended: either commit it once so the app runs instantly, **or** add `models/*.joblib` to `.gitignore` and let `python main.py` rebuild it (documented in the README either way).

## 3. Exact git commands

```bash
cd Retail-Sales-Forecasting-Inventory-Optimization

# one-time identity (skip if already configured)
git config --global user.name "Your Name"
git config --global user.email "you@example.com"

git init -b main
git add .
git commit -m "chore: initial project structure with pipeline, app and docs"

# create the empty repo on github.com first, then:
git remote add origin https://github.com/<your-username>/Retail-Sales-Forecasting-Inventory-Optimization.git
git push -u origin main
```

Later pushes:

```bash
git add .
git commit -m "feat: add low-stock alert tab styling and tests"
git push
```

## 4. Suggested commit-message strategy

Conventional prefixes keep history readable:

| Stage | Commit message |
|---|---|
| Day 1 | `chore: initialise project structure, requirements and config` |
| Day 2 | `feat: add synthetic retail data generator with inventory simulation` |
| Day 2 | `feat: add data validation and cleaning with quality report` |
| Day 3 | `feat: add EDA module and analytical charts` |
| Day 4 | `feat: add leakage-safe feature engineering with unit tests` |
| Day 5 | `feat: add Random Forest forecaster with seasonal-naive baseline` |
| Day 5 | `feat: add Croston/SBA for intermittent demand series` |
| Day 6 | `feat: add inventory optimizer (safety stock, ROP, EOQ)` |
| Day 7 | `feat: add Streamlit dashboard with 8 functional sections` |
| Day 7 | `feat: add reorder alerts, reports and CSV exports` |
| Day 8 | `test: add 71 pytest cases incl. AppTest` |
| Day 8 | `docs: add README, methodology docs and troubleshooting guide` |
| Day 8 | `chore: add Playwright screenshot automation and captured proof` |

## 5. README publishing checklist

- [x] Title, problem statement, industry relevance, business value
- [x] Tech stack + architecture diagram + folder structure
- [x] Install (Windows/macOS) & run instructions
- [x] Dataset documentation (synthetic label front and centre)
- [x] Real results table (MASE 0.722 vs baseline 1.019)
- [x] Embedded screenshots from `images/screenshots/`
- [x] Testing section (71 defined automated test cases included)
- [x] Future improvements & limitations
- [x] No fake deployment URL, no fabricated metrics

## 6. Proof-building plan (8-day commit schedule)

| Day | Commit what | Proof asset | Commit message |
|---|---|---|---|
| 1 | structure, config, requirements | terminal screenshot of folder tree | `chore: initialise project structure…` |
| 2 | data generator + cleaner | `02_dataset_preview.png`, `03_preprocessing_results.png` | `feat: synthetic generator + cleaning…` |
| 3 | EDA module + graphs | `01_sales_trend.png`, `03_category_analysis.png` | `feat: EDA and analytical charts` |
| 4 | feature engineering | test output for leakage tests | `feat: leakage-safe features` |
| 5 | forecasting model | `08_actual_vs_predicted.png`, metrics table | `feat: RF + baseline + Croston` |
| 6 | inventory optimizer | `10_inventory_optimization.png`, formulas doc | `feat: SS/ROP/EOQ engine` |
| 7 | dashboard + alerts | `01_dashboard_overview.png`, `11_reorder_alerts.png`, `12_low_stock_alerts.png` | `feat: Streamlit dashboard` |
| 8 | tests + docs + screenshots | `pytest -q → 71 test cases defined and executed after dependencies are installed`, full `images/` | `test/docs/chore: …` |

Tips:

- Pin the repository; add the demo GIF later if you record one.
- Use GitHub's **About** sidebar to set the topics (they drive discovery).
- Write the README so a recruiter understands the project in 60 seconds: problem → approach → results → screenshots → how to run.

## 7. What NOT to do (project rules)

- ❌ no fabricated live-deployment URL or "Demo" badge pointing nowhere
- ❌ no fake accuracy numbers — only metrics printed by `python main.py`
- ❌ no secrets, API keys or `.env` files
- ❌ no placeholder screenshots or mock UI images
- ❌ no personal attribution or unrelated branding

## 8. Quick verification before the first push

```bash
pytest -q                     # 71 test cases
python main.py                # rebuilds outputs/
git status                    # no caches/secrets staged
du -sh .                      # sanity-check size
```
