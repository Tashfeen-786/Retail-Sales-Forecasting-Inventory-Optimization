# Inventory Optimization Methodology

The forecasting layer answers *"how much will sell?"* — this layer answers **"when do I order and how much?"** for every store-product combination.

## 1. Policy: continuous-review (Q, R)

- Inventory is monitored continuously.
- When stock falls below the **reorder point R**, place an order for **Q units**.
- Q blends the **EOQ** (cost-optimal lot size) with the **coverage gap** (ROP − on-hand).

Implemented in `src/inventory/optimizer.py::compute_inventory_policy()`.

## 2. The five calculations

### A. Demand during lead time

```
μL = Σ forecast[d]  for d = 1 .. L        (L = supplier lead time, days)
```

Uses the model's daily forecast over the actual lead-time window — not a flat average.

### B. Uncertainty during lead time

```
σd  = std of out-of-sample forecast residuals (28-day hold-out, per series)
σL  = σd × √L                    (iid assumption across lead-time days)
```

Per-series σ falls back to the global residual std when a series has too few test points.

### C. Safety stock

```
SS = z × σL
```

`z` comes from the standard normal for the target service level (SciPy `norm.ppf`):

| Service level | z |
|---|---|
| 90 % | 1.282 |
| **95 % (default)** | **1.645** |
| 99 % | 2.326 |

### D. Reorder point

```
ROP = μL + SS
```

Ordering at ROP means the shipment arrives roughly when stock would otherwise hit the safety margin.

### E. Economic Order Quantity

```
D  = annual demand = mean(daily forecast) × 365
K  = ordering cost per order (₹)
H  = unit_cost × holding_cost_rate          (₹/unit/year)

EOQ = √( (2 × D × K) / H )
```

Balances ordering frequency against holding cost.

### Recommended order quantity

```
deficit = ROP − on_hand
Q = 0                                  if deficit ≤ 0        # stock above ROP
Q = ⌈ max(EOQ, deficit) ⌉             otherwise             # never negative
```

Rounded up to whole units; `EOQ = 0` (no forecast demand) → no order.

## 3. Status, priority & action

| Condition | Status | Priority | Action |
|---|---|---|---|
| `on_hand < μL` | Stockout Risk | **Critical** | order Q immediately, consider expediting |
| `on_hand < ROP` | Low Stock | **High** | reorder now (Q units) |
| days-of-cover > 60 (or zero forecast demand with stock) | Overstocked | **Medium** | pause buying, run a promotion |
| otherwise | Healthy | None | no action |

`days_of_cover = on_hand / mean(daily forecast)`.

## 4. Worked example (real numbers from the dashboard)

For *Basmati Rice 5kg · Store S01* with defaults from the dataset:

| Input | Value |
|---|---|
| Forecast over lead time (L = 5 d) | μL ≈ 163 units |
| Residual σd (hold-out) | ≈ 8.3 units/day |
| σL = 8.3 × √5 | ≈ 18.5 units |
| z (95 %) | 1.6449 |
| **Safety stock = 1.6449 × 18.5** | **≈ 30 units** |
| **ROP = 163 + 30** | **≈ 193 units** |
| Annual demand (forecast-based) | ≈ 9,079 units |
| EOQ = √(2 × 9079 × 700 / (478 × 0.22)) | ≈ 445 units |
| On-hand | 272 units (11 days of cover) |
| Decision | on-hand > ROP → **no order today** (Healthy) |

The dashboard reproduces this calculation live for any combination of:

- **current stock on hand** (number input)
- **supplier lead time** (slider 1–30 days, capped by the forecast horizon)
- **target service level** (slider 80–99 %)
- **unit cost, ordering cost, holding cost rate** (number inputs)

and always shows the `assumptions` dictionary (policy, formulas, uncertainty source, promo assumption) under the results.

## 5. Guard-rails (invalid input handling)

`validate_inputs()` rejects, with clear messages:

- lead time < 1 day or > 30-day forecast horizon
- service level outside (0, 1)
- negative stock, unit cost or ordering cost
- holding rate ≤ 0 (EOQ undefined)
- forecast array shorter than the lead time

Covered by `tests/test_inventory.py` including hand-computed EOQ/SS/ROP assertions.

## 6. Batch recommendations

`build_recommendations()` applies the policy to all 84 series with their dataset defaults (lead time, costs, service level 95 %) and writes `outputs/forecasts/inventory_recommendations.csv`:

```
store, product, on_hand, μL, σL, SS, ROP, EOQ, annual demand,
days of cover, order qty, order value (₹), status, priority, action,
stock-out days last 28, ...
```

Latest bundled snapshot: **19 Critical · 4 High · 3 Medium (overstock) · 58 Healthy** — total recommended purchase value ₹18.4 L, aggregate safety stock 2,368 units.

## 7. Assumptions (stated, not hidden)

1. Lead-time demand ≈ sum of point forecasts; uncertainty scales with `√L` (iid residuals).
2. Residual std from the 28-day hold-out represents future uncertainty.
3. Future promotions are unknown → assumed off in the horizon.
4. Single-echelon, single-warehouse policy; no MOQ/quantity-discount constraints beyond EOQ.
5. Service level targets the probability of **not** stocking out during lead time (Type-1 service).
6. All inputs are user-adjustable; the app never hides which numbers were used.
