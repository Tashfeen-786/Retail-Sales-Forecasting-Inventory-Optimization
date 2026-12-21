"""
Virtual retail environment - synthetic dataset generator.

This module simulates a realistic multi-store, multi-product retail business
WITHOUT any real company data:

  * 3 stores x 28 products x 720 days of daily history
  * seasonal demand (festive / summer peaks), weekly patterns, trends
  * promotions with discount-driven demand lift
  * random demand fluctuations (Poisson + log-normal noise)
  * continuous inventory depletion, replenishment orders with lead time
  * genuine stock-out situations (censored demand, stockout_flag = 1)
  * high-demand, low-demand and intermittent (zero-heavy) products

The generator is fully reproducible (fixed random seed) and every row is
clearly labelled as SYNTHETIC data.

Usage:
    from src.data.generate_dataset import generate_retail_dataset
    df = generate_retail_dataset()               # in-memory DataFrame
    generate_retail_dataset(save_path="...")     # also writes CSV
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config as C  # noqa: E402

# --------------------------------------------------------------------------- #
# Product catalogue - demand profiles & supply parameters (all synthetic)
# --------------------------------------------------------------------------- #
# seasonality: "none" | "festive" (Sep-Nov peak) | "summer" (Apr-Jun peak)
# trend: multiplicative growth per year (>1 rising, <1 declining)
# promo_sensitivity: demand lift multiplier for discount (1.5 => +45% at 30% off)
# weekend: how strongly the item sells more on Sat/Sun (0 = not at all)
ITEM_CATALOG = [
    # ---- Grocery ----------------------------------------------------------
    dict(item_id="I01", product_name="Basmati Rice 5kg", category="Grocery",
         base_demand=45, price=620, unit_cost=478, lead_time=5, ordering_cost=700,
         holding_rate=0.22, promo_sens=0.6, trend=1.02, season="none", weekend=0.4),
    dict(item_id="I02", product_name="Toor Dal 1kg", category="Grocery",
         base_demand=30, price=160, unit_cost=121, lead_time=5, ordering_cost=600,
         holding_rate=0.24, promo_sens=0.7, trend=1.05, season="none", weekend=0.5),
    dict(item_id="I03", product_name="Refined Cooking Oil 1L", category="Grocery",
         base_demand=35, price=145, unit_cost=114, lead_time=6, ordering_cost=650,
         holding_rate=0.20, promo_sens=1.1, trend=0.97, season="none", weekend=0.4),
    dict(item_id="I04", product_name="Wheat Flour 5kg", category="Grocery",
         base_demand=28, price=250, unit_cost=192, lead_time=5, ordering_cost=550,
         holding_rate=0.22, promo_sens=0.6, trend=0.90, season="none", weekend=0.3),
    # ---- Beverages --------------------------------------------------------
    dict(item_id="I05", product_name="Tea Leaves 500g", category="Beverages",
         base_demand=25, price=260, unit_cost=198, lead_time=6, ordering_cost=600,
         holding_rate=0.25, promo_sens=0.9, trend=1.03, season="none", weekend=0.4),
    dict(item_id="I06", product_name="Coffee Powder 250g", category="Beverages",
         base_demand=18, price=320, unit_cost=238, lead_time=7, ordering_cost=650,
         holding_rate=0.25, promo_sens=1.0, trend=1.08, season="none", weekend=0.5),
    dict(item_id="I07", product_name="Mango Juice 1L", category="Beverages",
         base_demand=20, price=110, unit_cost=79, lead_time=6, ordering_cost=550,
         holding_rate=0.28, promo_sens=1.6, trend=1.04, season="summer", weekend=0.8),
    dict(item_id="I08", product_name="Cola 750ml", category="Beverages",
         base_demand=40, price=45, unit_cost=31, lead_time=4, ordering_cost=500,
         holding_rate=0.30, promo_sens=1.7, trend=1.00, season="summer", weekend=1.0),
    # ---- Snacks -----------------------------------------------------------
    dict(item_id="I09", product_name="Potato Chips 150g", category="Snacks",
         base_demand=35, price=50, unit_cost=34, lead_time=4, ordering_cost=500,
         holding_rate=0.30, promo_sens=1.6, trend=1.06, season="none", weekend=1.1),
    dict(item_id="I10", product_name="Chocolate Bar 100g", category="Snacks",
         base_demand=42, price=60, unit_cost=41, lead_time=5, ordering_cost=550,
         holding_rate=0.28, promo_sens=1.5, trend=1.07, season="festive", weekend=1.0),
    dict(item_id="I11", product_name="Butter Cookies 400g", category="Snacks",
         base_demand=16, price=150, unit_cost=110, lead_time=6, ordering_cost=600,
         holding_rate=0.26, promo_sens=1.3, trend=1.01, season="festive", weekend=0.7),
    dict(item_id="I12", product_name="Namkeen Mix 500g", category="Snacks",
         base_demand=22, price=130, unit_cost=94, lead_time=5, ordering_cost=550,
         holding_rate=0.27, promo_sens=1.2, trend=1.02, season="festive", weekend=0.9),
    # ---- Household --------------------------------------------------------
    dict(item_id="I13", product_name="Detergent Powder 2kg", category="Household",
         base_demand=20, price=240, unit_cost=178, lead_time=7, ordering_cost=650,
         holding_rate=0.22, promo_sens=1.2, trend=1.02, season="none", weekend=0.6),
    dict(item_id="I14", product_name="Dishwash Bar", category="Household",
         base_demand=26, price=30, unit_cost=20, lead_time=4, ordering_cost=450,
         holding_rate=0.30, promo_sens=1.4, trend=0.98, season="none", weekend=0.5),
    dict(item_id="I15", product_name="Toilet Cleaner 1L", category="Household",
         base_demand=14, price=180, unit_cost=134, lead_time=7, ordering_cost=600,
         holding_rate=0.24, promo_sens=1.3, trend=1.05, season="none", weekend=0.6),
    dict(item_id="I16", product_name="Garbage Bags Pack", category="Household",
         base_demand=12, price=90, unit_cost=61, lead_time=6, ordering_cost=500,
         holding_rate=0.26, promo_sens=1.1, trend=1.03, season="none", weekend=0.5),
    # ---- Personal Care ----------------------------------------------------
    dict(item_id="I17", product_name="Shampoo 340ml", category="Personal Care",
         base_demand=18, price=380, unit_cost=284, lead_time=8, ordering_cost=700,
         holding_rate=0.25, promo_sens=1.4, trend=1.10, season="none", weekend=0.8),
    dict(item_id="I18", product_name="Soap Pack of 4", category="Personal Care",
         base_demand=30, price=160, unit_cost=117, lead_time=6, ordering_cost=600,
         holding_rate=0.24, promo_sens=1.3, trend=1.02, season="none", weekend=0.6),
    dict(item_id="I19", product_name="Toothpaste 150g", category="Personal Care",
         base_demand=22, price=120, unit_cost=87, lead_time=6, ordering_cost=600,
         holding_rate=0.25, promo_sens=1.2, trend=1.04, season="none", weekend=0.5),
    dict(item_id="I20", product_name="Face Wash 100g", category="Personal Care",
         base_demand=10, price=240, unit_cost=174, lead_time=8, ordering_cost=650,
         holding_rate=0.26, promo_sens=1.5, trend=1.20, season="none", weekend=0.9),
    # ---- Electronics (low velocity, long lead times) ----------------------
    dict(item_id="I21", product_name="USB-C Charging Cable", category="Electronics",
         base_demand=8, price=250, unit_cost=139, lead_time=14, ordering_cost=900,
         holding_rate=0.20, promo_sens=1.2, trend=1.12, season="none", weekend=0.9),
    dict(item_id="I22", product_name="Wireless Mouse", category="Electronics",
         base_demand=5, price=700, unit_cost=428, lead_time=16, ordering_cost=1000,
         holding_rate=0.18, promo_sens=1.1, trend=0.82, season="none", weekend=1.0),
    dict(item_id="I23", product_name="Wireless Earbuds", category="Electronics",
         base_demand=3, price=1500, unit_cost=945, lead_time=18, ordering_cost=1100,
         holding_rate=0.18, promo_sens=1.3, trend=1.15, season="festive", weekend=1.2),
    dict(item_id="I24", product_name="Power Bank 10000mAh", category="Electronics",
         base_demand=4, price=1200, unit_cost=770, lead_time=17, ordering_cost=1050,
         holding_rate=0.19, promo_sens=1.2, trend=1.06, season="none", weekend=1.1),
    # ---- Seasonal / intermittent speciality products ----------------------
    dict(item_id="I25", product_name="Wedding Gift Hamper", category="Specialty",
         base_demand=0.55, price=2500, unit_cost=1690, lead_time=12, ordering_cost=1200,
         holding_rate=0.20, promo_sens=0.8, trend=1.05, season="festive", weekend=1.3),
    dict(item_id="I26", product_name="Diwali Special Combo", category="Specialty",
         base_demand=0.45, price=1800, unit_cost=1240, lead_time=10, ordering_cost=1000,
         holding_rate=0.22, promo_sens=0.9, trend=1.10, season="festive", weekend=1.2),
    dict(item_id="I27", product_name="Silver-Coated Diya Set", category="Specialty",
         base_demand=0.60, price=450, unit_cost=288, lead_time=9, ordering_cost=800,
         holding_rate=0.24, promo_sens=1.0, trend=1.04, season="festive", weekend=1.1),
    dict(item_id="I28", product_name="Birthday Party Pack", category="Specialty",
         base_demand=0.70, price=650, unit_cost=428, lead_time=8, ordering_cost=750,
         holding_rate=0.23, promo_sens=0.9, trend=1.02, season="none", weekend=1.6),
]

STORES = [
    dict(store_id="S01", store_name="S01 - City Centre", size_mult=1.00),
    dict(store_id="S02", store_name="S02 - Highway Mall", size_mult=0.75),
    dict(store_id="S03", store_name="S03 - Suburban Plaza", size_mult=1.15),
]

# Day-of-week base pattern (Mon..Sun) - weekend uplift handled per item
DOW_BASE = np.array([0.96, 0.94, 0.96, 1.00, 1.06, 1.14, 1.08])


# --------------------------------------------------------------------------- #
# Demand shaping helpers
# --------------------------------------------------------------------------- #
def _seasonal_factor(date: pd.Timestamp, season: str) -> float:
    """Yearly seasonality: 'festive' peaks in Oct-Nov, 'summer' peaks Apr-Jun."""
    month = date.month + date.day / 31.0
    if season == "festive":
        # peak around mid-October, secondary lift through Dec
        return 1.0 + 0.45 * np.exp(-((month - 10.3) ** 2) / 1.4) + 0.10 * np.exp(-((month - 12.5) ** 2) / 0.6)
    if season == "summer":
        return 1.0 + 0.35 * np.exp(-((month - 5.3) ** 2) / 3.0)
    return 1.0


def _trend_factor(date: pd.Timestamp, start: pd.Timestamp, annual_trend: float) -> float:
    years = (date - start).days / 365.25
    return float(annual_trend ** years)


# --------------------------------------------------------------------------- #
# Main generator
# --------------------------------------------------------------------------- #
def generate_retail_dataset(
    save_path: str | Path | None = None,
    seed: int = C.RANDOM_SEED,
    start: str = C.DATA_START,
    end: str = C.DATA_END,
) -> pd.DataFrame:
    """Simulate the virtual retail environment and return the daily dataset."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="D")
    n_days = len(dates)
    start_ts = dates[0]

    rows: list[dict] = []

    for store in STORES:
        for item in ITEM_CATALOG:
            # ---------------- inventory simulation state --------------------
            true_daily = max(item["base_demand"] * store["size_mult"], 0.05)
            weekly_cover = max(int(round(true_daily * 7)), 4)
            stock = int(rng.integers(weekly_cover, 2 * weekly_cover + 1))

            # Simulated retailer reorder policy:
            #  - reorder when stock drops below a lead-time-buffered point
            #  - slow movers (long lead time, low demand) are ordered in bulk
            #    (75 days of cover) which naturally creates OVERSTOCK situations
            #  - regular items are ordered to cover ~30 days
            sim_rop = int(np.ceil(true_daily * item["lead_time"] * rng.uniform(0.9, 1.3)
                                  + true_daily * 2))
            cover_days = 75 if true_daily < 10 else 30
            sim_order_qty = max(int(np.ceil(true_daily * cover_days)), 4)
            pending_arrival_day: int | None = None
            pending_qty = 0

            promo_prob = min(0.10 + 0.08 * item["promo_sens"], 0.30)

            for d_idx, date in enumerate(dates):
                # ---- 1. replenishment arrival --------------------------------
                if pending_arrival_day is not None and d_idx >= pending_arrival_day:
                    stock += pending_qty
                    pending_arrival_day, pending_qty = None, 0

                # ---- 2. promotion decision -----------------------------------
                on_promo = int(rng.random() < promo_prob)
                discount_pct = int(rng.integers(10, 31)) if on_promo else 0

                # ---- 3. expected (potential) demand --------------------------
                seasonal = _seasonal_factor(date, item["season"])
                trend = _trend_factor(date, start_ts, item["trend"])
                dow_factor = 1.0 + (DOW_BASE[date.dayofweek] - 1.0) * item["weekend"]
                promo_lift = 1.0 + item["promo_sens"] * (discount_pct / 100.0)
                noise = float(np.clip(rng.lognormal(0.0, 0.24), 0.30, 3.2))

                lam = (item["base_demand"] * store["size_mult"] * seasonal * trend
                       * dow_factor * promo_lift * noise)
                potential_demand = int(rng.poisson(lam))

                # ---- 4. sell what is available, record stock-out -------------
                sold = min(potential_demand, stock)
                stockout_flag = int(potential_demand > stock)
                stock -= sold

                # ---- 5. price of the day -------------------------------------
                price_today = round(item["price"] * (1 - discount_pct / 100.0), 2)

                rows.append({
                    "date": date,
                    "store_id": store["store_id"],
                    "store_name": store["store_name"],
                    "item_id": item["item_id"],
                    "product_name": item["product_name"],
                    "category": item["category"],
                    "price": price_today,
                    "qty_sold": sold,
                    "stock_on_hand": stock,
                    "stockout_flag": stockout_flag,
                    "on_promo": on_promo,
                    "discount_pct": discount_pct,
                    "supplier_lead_time_days": item["lead_time"],
                    "unit_cost": item["unit_cost"],
                    "ordering_cost": item["ordering_cost"],
                    "holding_cost_rate": item["holding_rate"],
                })

                # ---- 6. place replenishment order when stock is low ----------
                if pending_arrival_day is None and stock <= sim_rop:
                    # occasional supplier delay keeps the simulation realistic
                    delay = item["lead_time"] + (int(rng.integers(2, 8))
                                                 if rng.random() < 0.10 else 0)
                    pending_arrival_day = d_idx + delay
                    pending_qty = sim_order_qty

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    df["data_source"] = "SYNTHETIC (simulated - not real company data)"

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


if __name__ == "__main__":
    out = generate_retail_dataset(save_path=C.RAW_DATA_CSV)
    print(f"Generated {len(out):,} synthetic rows  |  "
          f"{out['store_id'].nunique()} stores x {out['item_id'].nunique()} products x "
          f"{out['date'].nunique()} days")
    print(f"Saved -> {C.RAW_DATA_CSV}")
