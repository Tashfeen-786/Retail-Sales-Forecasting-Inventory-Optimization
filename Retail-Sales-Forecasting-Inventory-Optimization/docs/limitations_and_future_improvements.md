# Limitations & Future Improvements

Clear separation between **what is implemented today** and **what is proposed**.

## 1. Implemented features (working & tested)

| Area | Implemented |
|---|---|
| Data | synthetic simulation (seeded), validation, cleaning with audit trail, CSV upload + schema gate |
| EDA | KPIs, top/bottom products, category/store rankings, daily & monthly trends, promo lift, CV/P0 variability, intermittency classification |
| Features | lag 1/7/14, rollmean 7/14, rollstd 7/14, dow/week/month, promo/discount, item/store codes — per series, leakage-tested |
| Models | global Random Forest · seasonal-naive baseline (lag 7) · Croston/SBA for intermittent series |
| Evaluation | chronological 28-day hold-out · MAE / RMSE / MASE · per-series + per-category reports · actual-vs-predicted charts |
| Forecasting | recursive 30-day horizon, non-negative predictions, graceful skip of short series |
| Inventory | μL, σL, safety stock, ROP, EOQ, order quantity, days-of-cover, status/priority/action, live adjustable calculator, batch recommendations |
| App | 8 functional sections, CSV upload, styled alert tabs, 8 downloadable reports, neutral project footer |
| Proof | 71 defined pytest cases (56 non-UI + 15 Streamlit AppTest), 10 analytical graphs, 14 Playwright screenshots, Markdown reports |
| Docs | README + 12 documents (architecture, methods, troubleshooting, GitHub, resume…) |

## 2. Known limitations (honest list)

1. **Synthetic data** — every metric reflects simulated demand, not a real retailer.
2. **Single hold-out** — one 28-day chronological window; no rolling-origin backtest or cross-validation over time.
3. **No external regressors** — holidays, weather, local events and price elasticity are not modelled (seasonality is learned implicitly from calendar features).
4. **Future promotions assumed off** — recursive forecasts set `on_promo = 0` because the future promo calendar is unknown.
5. **IID lead-time uncertainty** — `σL = σd × √L` assumes independent daily errors; real lead times are correlated and variable.
6. **Type-1 service level** — the target covers stock-out probability during lead time, not full fill-rate (Type-2) service.
7. **Global RF only** — no per-series tuning, no hyper-parameter search, no model selection per category.
8. **No drift monitoring** — nothing tracks accuracy decay after deployment (concept drift).
9. **Single-echelon inventory** — no warehouse→store network, no transhipment, no MOQ/supplier constraints beyond EOQ.
10. **Model artifact size** — the bundled `rf_regressor.joblib` is ≈50 MB; it is regenerable with `python main.py`.

## 3. Proposed future improvements

### Forecasting
- [ ] Rolling-origin backtesting with per-horizon accuracy curves (h = 1…30)
- [ ] Gradient boosting (XGBoost/LightGBM) and per-series model selection
- [ ] Dedicated intermittent methods: TSB, ADIDA, aggregate-demand approaches; probabilistic quantile forecasts
- [ ] Holiday/festival calendar regressors (Diwali, Eid, Christmas) and planned-promotion features
- [ ] Price elasticity / cross-product effects (category-level demand transfer)

### Inventory
- [ ] Variable / empirical lead-time distributions instead of `√L` scaling
- [ ] Fill-rate (Type-2) service constraints and newsvendor-style policies for fashion-like items
- [ ] Multi-echelon (DC → store) allocation and automated purchase-order generation
- [ ] Slow-mover markdown/clearance optimisation for overstocked SKUs

### Platform
- [ ] Forecast-drift & data-quality monitors with retraining triggers
- [ ] Experiment tracking (MLflow) and model registry
- [ ] Real-time dashboard fed by POS exports; ERP/API integration for actual POs
- [ ] Anomaly detection for unusual sales spikes (promotions gone viral, system errors)
- [ ] Multi-store hierarchical forecasting and store-cluster models

### Proof & portfolio
- [ ] 60-second demo GIF in the README
- [ ] CI pipeline (GitHub Actions) running `pytest -q` on push
- [ ] Docker image for one-command startup

## 4. Suggested upgrade path for a student

| Stage | Effort | Payoff |
|---|---|---|
| 1. Add rolling-origin backtests | small | much stronger evaluation story in interviews |
| 2. Holiday + promo regressors | small–medium | visible accuracy lift on seasonal products |
| 3. Quantile forecasts (predict P90) | medium | safety stock from forecast distributions, not residual σ |
| 4. MLflow + drift dashboard | medium | "MLOps" keyword on the resume |
| 5. API + Docker | small | deployable demo without violating the "no fake URL" rule (local Docker only) |
