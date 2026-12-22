# Business Insights Report

> All figures are computed from the **synthetic (simulated)** retail dataset bundled with this project. They demonstrate the analytics workflow - they are not real company results.

## 1. Overall performance

- **Total units sold:** 1,260,378
- **Total revenue:** INR 254,747,172
- **Average daily sales:** 1,750.5 units/day
- **Coverage:** 28 products x 3 stores x 720 days (2025-01-01 to 2026-12-21)
- **Stock-out rate:** 1.5% of store-days
- **Promotional coverage:** 19.29% of rows were on promotion

## 2. Product insights

- **Best-selling product:** Chocolate Bar 100G (112,356 units, INR 6,350,431)
- **Lowest-selling product:** Diwali Special Combo (1,222 units)
- **Top category by revenue:** Grocery (37.1% of revenue)
- **Demand mix:** 72 regular / 1 erratic / 11 intermittent store-product series

## 3. Promotion insights

- Average uplift on promotion: **28.3%** more units/day vs non-promotional days
- Discount buckets show a rising demand response with deeper discounts (see `images/graphs/06_promo_impact.png`)

## 4. Inventory & replenishment insights

- **19** store-product combinations are at **critical stock-out risk** (on-hand < expected lead-time demand)
- **4** combinations are at/below the reorder point (reorder now)
- **3** combinations are **overstocked** (> 60 days of cover)
- **58** combinations are healthy - no action required
- Total recommended purchase value: **INR 1,839,875**
- Aggregate safety stock held across the assortment: **2,368 units**

### How these numbers are produced

1. Demand forecast (Random Forest / Croston) -> expected lead-time demand `mu_L`
2. `Safety Stock = z x sigma_d x sqrt(lead time)`
3. `Reorder Point = mu_L + Safety Stock`
4. `EOQ = sqrt(2 x annual demand x ordering cost / annual holding cost)`
5. `Order Qty = ceil(max(EOQ, ROP - on_hand))` only when stock falls below the reorder point

## 5. Business value demonstrated

- **Fewer stock-outs:** reorder points sized on forecasted lead-time demand + safety stock flag products before they run dry
- **Lower holding cost:** EOQ caps order sizes so working capital is not tied up in excess stock
- **Clear priorities:** critical / high / medium alerts let planners act on the biggest risks first
- **Promotion planning:** measured promo lift supports discount decisions
