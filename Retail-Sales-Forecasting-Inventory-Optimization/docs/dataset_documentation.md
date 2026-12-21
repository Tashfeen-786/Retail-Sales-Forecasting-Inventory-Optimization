# Dataset Documentation

## 1. Source & labelling

There is no access to real retail company data, so the project ships a **fully simulated dataset** produced by `src/data/generate_dataset.py`:

- **Every row** carries `data_source = "SYNTHETIC (simulated - not real company data)"`.
- Generation is deterministic: `RANDOM_SEED = 42` (`src/config.py`).
- Regenerate any time with `python main.py --regenerate`.

> The dataset (and every number derived from it) demonstrates the analytics workflow. It does **not** represent any real retailer's performance.

## 2. Scale

| Property | Value |
|---|---|
| Stores | 3 (S01 City Centre, S02 Highway Mall, S03 Suburban Plaza) |
| Products | 28 across 7 categories (Grocery, Beverages, Snacks, Household, Personal Care, Electronics, Specialty) |
| Period | 2025-01-01 → 2026-12-21 (720 days, daily grid, no gaps) |
| Rows | 3 × 28 × 720 = **60,480** |
| Store-product series | 84 |

## 3. Schema

| Column | Type | Meaning |
|---|---|---|
| `date` | date | calendar day of the observation |
| `store_id` | str | store identifier (S01–S03) |
| `item_id` | str | product identifier (I01–I28) |
| `product_name` | str | human-readable product name |
| `category` | str | product category (standardised, title-case) |
| `price` | float | effective selling price of the day (₹, after discount) |
| `qty_sold` | int | units actually sold (censored on stock-out days) |
| `stock_on_hand` | int | end-of-day inventory units |
| `stockout_flag` | {0,1} | 1 = demand exceeded stock that day |
| `on_promo` | {0,1} | 1 = product on promotion that day |
| `discount_pct` | int | discount depth 10–30 % when on promo, else 0 |
| `supplier_lead_time_days` | int | supplier replenishment lead time (4–18 d) |
| `unit_cost` | float | retailer's cost per unit (₹) |
| `ordering_cost` | float | fixed cost per purchase order (₹) |
| `holding_cost_rate` | float | annual holding cost as a fraction of unit value |
| `data_source` | str | synthetic-data label |
| `store_name` | str | friendly store label (extra column) |

## 4. What the simulation produces

1. **Seasonality** — festive peak (Sep–Nov, strongest in Oct) for sweets/gifts/chocolate; summer peak (Apr–Jun) for beverages.
2. **Weekly patterns** — day-of-week baseline (quiet Mon–Tue, strong Sat–Sun) scaled by how weekend-sensitive each product is.
3. **Trends** — products rise (Face Wash +20 %/yr, Earbuds +15 %/yr) or decline (Wireless Mouse −18 %/yr, Wheat Flour −10 %/yr).
4. **Promotions** — ~19 % of rows on promo with 10–30 % discounts; lift = `1 + promo_sensitivity × discount` (up to +51 %).
5. **Demand noise** — log-normal multiplicative noise (σ = 0.24, clipped) on top of a Poisson draw.
6. **Inventory dynamics** — reorder threshold buffered on lead time; slow movers ordered in bulk (75 days cover → overstock); regular items ~30 days cover.
7. **Stock-outs** — 10 % of orders arrive 2–7 days late; demand spikes drain stock; censored days are flagged.
8. **Demand mix** — 72 regular / 1 erratic / 11 intermittent series (P0 ≥ 0.4), giving zero-heavy products for the Croston/SBA path.

Observed after generation: stock-out rate **1.5 %** of store-days, promo share **19.3 %**.

## 5. Cleaning pipeline (what happens to the raw file)

| # | Step | Action | Reported? |
|---|---|---|---|
| 1 | Required columns | hard failure if any required column is missing | ✅ error |
| 2 | Date conversion | `errors="coerce"`; unparseable dates removed | ✅ count |
| 3 | Numeric coercion | non-numeric cells → NaN, counted per column | ✅ count |
| 4 | Duplicates | duplicate `(store_id, item_id, date)` rows removed (first kept) | ✅ count |
| 5 | Negative sales | rows with `qty_sold < 0` removed | ✅ count |
| 6 | Negative stock | `stock_on_hand < 0` clamped to 0 | ✅ count |
| 7 | Missing values | `qty_sold` NaN removed; promo/discount/flag → 0; rows missing critical supply columns dropped | ✅ count |
| 8 | Standardisation | category/product names trimmed, whitespace collapsed, title-cased | ✅ count |
| 9 | Stock-out validation | flag normalised to {0,1}; censoring inconsistencies listed as warnings | ✅ count/warning |
| 10 | Sort | by store, item, date | — |

Outputs: `data/processed/retail_sales_cleaned.csv`, `outputs/reports/data_quality_report.md`, `outputs/reports/data_quality_report.json`.

The bundled data passes cleaning with **0 rows removed** (the generator writes valid data by construction) — the machinery exists for user uploads and is exercised by the test suite with deliberately broken fixtures.

## 6. Uploading your own dataset

*Dataset Management → Upload your own CSV dataset*

1. **Schema gate** (`validate_dataset`) — all `REQUIRED_COLUMNS` must exist, ≥ 1 row, parseable dates. Missing columns are listed explicitly; extra columns are reported as warnings and ignored.
2. **Cleaning** (`clean_dataframe`) — same pipeline as above, with its own quality report.
3. **Activation** — the cleaned upload becomes the *active dataset* for Overview / Dataset / Sales Analysis pages (radio switch back to the bundled data at any time). Forecasting and inventory pages keep using the model trained on the bundled dataset — the UI states this clearly.

Expected columns for upload:

```
date, store_id, item_id, product_name, category, price, qty_sold,
stock_on_hand, stockout_flag, on_promo, discount_pct,
supplier_lead_time_days, unit_cost, ordering_cost, holding_cost_rate
```

## 7. Demand censoring note

On `stockout_flag = 1` days, `qty_sold` measures **what was available**, not what customers wanted. Training and evaluation therefore use `stockout_flag = 0` rows only, while features are still built from the full observed history. This is the standard "censored demand" treatment and is documented in the model evaluation report.
