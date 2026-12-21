# Forecasting Methodology

## 1. Problem framing

| Setting | Choice | Why |
|---|---|---|
| Grain | store_id × item_id × day | matches replenishment decisions (per-store per-product) |
| Target `y` | `qty_sold` (units/day) | what has to be stocked |
| Horizon | 30 days generated, 7/14/30 selectable in UI | covers long supplier lead times (up to 18 days) |
| History | 720 days (~2 years) | ≫ the ≥ 52 weeks recommended in the spec |
| Hold-out | last **28 days**, chronological | future rows never leak into training |

## 2. Feature engineering (`src/forecasting/features.py`)

Built **independently for each store-product series**, sorted by date:

| Group | Features | Leakage guard |
|---|---|---|
| Lags | `lag_1`, `lag_7`, `lag_14` | `shift(L)` — only past sales |
| Rolling | `rollmean_7`, `rollmean_14`, `rollstd_7`, `rollstd_14` | `shift(1).rolling(w)` — window ends **yesterday** |
| Calendar | `dow`, `week_of_year`, `month` | known in advance |
| Promotion | `on_promo`, `discount_pct` | planned decision variables |
| Identity | `item_code`, `store_code` | ordinal codes for the global model |

- Cold-start rows (first 14 days per series) carry NaN lags → dropped and counted (`cold_start_rows_dropped`), never silently ignored.
- For **future** recursive steps the promotion calendar is assumed empty (`on_promo = 0`, `discount_pct = 0`) — a documented assumption.
- Correctness (including "window excludes day t") is enforced by `tests/test_features.py`.

## 3. Models

### 3.1 Main model — RandomForestRegressor (global)

One model across all 84 series (item/store codes let it learn product-specific behaviour):

```
n_estimators = 200, max_depth = 12, min_samples_leaf = 2,
random_state = 42, n_jobs = -1
```

- Trained on rows with `stockout_flag = 0` (uncensored demand).
- Predictions clipped at 0 — negative demand is impossible.

### 3.2 Baseline — seasonal naive

`pred[t] = qty[t − 7]` (same weekday one week earlier). Every serious forecaster must beat "last week"; MASE is scaled by this baseline's in-sample error.

### 3.3 Intermittent demand — Croston / SBA

Series whose **training zero-demand share P0 ≥ 0.40** (12 of 84 series — wedding hampers, Diwali combos, diya sets, party packs) are forecast with Croston's method:

1. split history into non-zero demand sizes `z` and inter-arrival intervals `p`;
2. exponentially smooth each with `α = 0.15`;
3. forecast rate `ẑ / p̂`;
4. **SBA bias correction** multiplies the rate by `(1 − α/2)`.

Rationale: gradient-boosted trees systematically over-predict zeros on zero-heavy series; Croston/SBA is the classic inventory-appropriate alternative (implemented in `croston_forecast()`, unit-tested).

## 4. Training & evaluation protocol

```
|────────────── train (date < 2026-11-23) ──────────────|── hold-out 28 d ──|
        56,868 rows (RF fit, Croston fit, MASE scale)      2,380 rows (scores)
```

- **Chronological split** — no random shuffling of time.
- Per-series evaluation on **non-censored** hold-out rows.
- **Hybrid prediction** = Croston/SBA for intermittent series, RF for the rest.
- Metrics (`src/forecasting/metrics.py`):
  - `MAE` = mean |error| (units/day)
  - `RMSE` = quadratic mean error (penalises big misses)
  - `MASE` = MAE / in-sample seasonal-naive error (m = 7) — **< 1 beats the baseline**; NaN when the scale is 0.

## 5. Results (real output of `python main.py`)

| Method | MAE | RMSE | Mean MASE |
|---|---|---|---|
| **Hybrid (RF + Croston/SBA)** | **5.559** | **8.375** | **0.722** |
| Random Forest only | 5.564 | 8.375 | 0.727 |
| Seasonal naive baseline | 8.150 | – | 1.019 |

- Hybrid MASE **0.722** → ~28 % better than the seasonal-naive baseline on average.
- By category (mean MASE): Beverages 0.62 · Household 0.66 · Grocery 0.69 · Snacks 0.73 · Personal Care 0.75 · Electronics 0.75 · Specialty 0.85.
- Intermittent series: MASE 0.58–1.16 (Croston beats or matches naive on 10 of 12; the two slightly above 1.0 are the slowest-moving hampers — documented honestly in the report).

Artifacts: `outputs/reports/model_evaluation_report.md`, `model_evaluation.csv`, `outputs/forecasts/test_predictions.csv`.

## 6. Recursive multi-step forecasting

`forecast_series()` walks the horizon one day at a time:

```
state = last 28+ observed days
for each future day t+1..t+30:
    row   = build_feature_row(state, t+1)      # lags/rolls from state only
    ŷ     = max(0, RF.predict(row))
    state = state + [ŷ at t+1]                 # prediction feeds the next step
```

- Intermittent series skip recursion — the constant Croston rate is returned directly.
- Series with < 14 days of history are skipped gracefully (counted as warnings).
- Output: `outputs/forecasts/forecast_next30.csv` (2,520 rows = 84 series × 30 days) with the `method` column showing which model produced each forecast.

## 7. Honest limitations

- Metrics come from a **single 28-day hold-out of synthetic data** — a production system would use rolling-origin backtests and monitoring.
- No holiday/price/weather regressors; future promotions assumed off.
- MASE for intermittent series can be unstable when the naive scale is tiny (reported as NaN rather than invented).
- The model artefact (≈50 MB) can be regenerated with `python main.py`.
