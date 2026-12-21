# Data Quality Report

> Generated automatically by the cleaning pipeline. All data in this project is **synthetic** (simulated) unless an alternative CSV is uploaded by the user.

## Summary

| Metric | Value |
|---|---|
| Rows before cleaning | 60,480 |
| Rows after cleaning | 60,480 |
| Rows removed | 0 |
| Stores | 3 |
| Products | 28 |
| Categories | 7 |
| Date range | 2025-01-01 to 2026-12-21 |
| Stock-out days | 905 (1.5%) |

## Cleaning steps - what changed and why

| # | Step | Action taken | Rows affected |
|---|---|---|---|
| 1 | Date conversion | pd.to_datetime(errors='coerce'); unparseable dates removed | 0 |
| 2 | Duplicate records | duplicate (store_id, item_id, date) rows removed | 0 |
| 3 | Negative sales validation | rows with negative qty_sold removed (invalid records) | 0 |
| 4 | Negative stock validation | negative stock_on_hand clamped to 0 | 0 |
| 5 | Missing values | qty_sold NaN removed (0); promo/discount/flag filled with 0; rows missing critical supply columns dropped (0) | 0 |
| 6 | Category standardisation | category/product names trimmed, whitespace collapsed, title-cased | 0 |
| 7 | Stockout validation | flag normalised to {0,1} (0 invalid values fixed); 293 censoring inconsistencies detected | 293 |

## Warnings

- 293 row(s) show sales while stockout_flag=1 (demand-censoring inconsistency) - rows kept and reported.

## Notes

- Stock-out days keep `stockout_flag = 1`; on those days `qty_sold` is **censored** (sales are limited by stock, not by demand).
- The forecasting model trains on non-stock-out rows only (`stockout_flag = 0`) so that censored demand does not bias the model.
- No row is removed without being counted in the table above.
