"""
Inventory optimisation - forecast-to-replenishment translation.

Implemented formulas (continuous-review (Q, R) policy):

  A. Demand during lead time :  mu_L = sum of forecast over lead-time days
  B. Safety stock            :  SS   = z * sigma_L,  sigma_L = sigma_d * sqrt(L)
  C. Reorder point           :  ROP  = mu_L + SS
  D. EOQ                     :  EOQ  = sqrt( (2 * D * K) / H ),
                                D = annual demand, K = ordering cost,
                                H = unit_cost * holding_cost_rate
  E. Order quantity          :  Q    = ceil( max(EOQ, ROP - on_hand) )
                                only when on_hand < ROP, otherwise 0.

z (service-level factor) comes from the standard normal distribution
(95% -> 1.645, 99% -> 2.326).

Every recommendation is returned together with the assumptions used, so the
dashboard can show *why* a number was produced.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config as C  # noqa: E402


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
def validate_inputs(lead_time_days, service_level, on_hand,
                    unit_cost, ordering_cost, holding_cost_rate) -> None:
    """Raise ValueError on inputs that would produce invalid recommendations."""
    if lead_time_days is None or int(lead_time_days) < 1:
        raise ValueError("Lead time must be at least 1 day.")
    if int(lead_time_days) > C.MAX_LEAD_TIME_DAYS:
        raise ValueError(f"Lead time cannot exceed the forecast horizon "
                         f"({C.MAX_LEAD_TIME_DAYS} days).")
    if not (0.0 < float(service_level) < 1.0):
        raise ValueError("Service level must be between 0 and 1 (e.g. 0.95).")
    if float(on_hand) < 0:
        raise ValueError("Current stock (on-hand) cannot be negative.")
    if float(unit_cost) < 0 or float(ordering_cost) < 0:
        raise ValueError("Unit cost and ordering cost cannot be negative.")
    if float(holding_cost_rate) <= 0:
        raise ValueError("Holding cost rate must be greater than 0 "
                         "(e.g. 0.22 = 22% per year).")


# --------------------------------------------------------------------------- #
# Core calculations
# --------------------------------------------------------------------------- #
def z_score(service_level: float) -> float:
    """Service-level factor from the standard normal distribution."""
    if not (0.0 < service_level < 1.0):
        raise ValueError("Service level must be between 0 and 1.")
    return float(norm.ppf(service_level))


def compute_inventory_policy(
    forecast: np.ndarray,
    residual_std: float,
    on_hand: float,
    lead_time_days: int,
    service_level: float = C.DEFAULT_SERVICE_LEVEL,
    annual_demand: float = 0.0,
    ordering_cost: float = 0.0,
    unit_cost: float = 0.0,
    holding_cost_rate: float = 0.0,
    overstock_days: float = C.OVERSTOCK_DAYS_OF_COVER,
) -> dict:
    """Return a full replenishment recommendation with its assumptions.

    Parameters
    ----------
    forecast       : daily demand forecast covering at least lead_time_days
    residual_std   : historical forecast-error std (daily demand uncertainty)
    on_hand        : current stock on hand (units)
    lead_time_days : supplier lead time in days
    service_level  : target probability of not stocking out (0-1)
    annual_demand  : expected annual demand (units/year)
    ordering_cost  : cost per order (K)
    unit_cost      : cost per unit
    holding_cost_rate : annual holding cost as a fraction of unit value
    """
    forecast = np.asarray(forecast, dtype=float)
    if len(forecast) < lead_time_days:
        raise ValueError(
            f"Forecast horizon ({len(forecast)} days) is shorter than the "
            f"lead time ({lead_time_days} days)."
        )
    validate_inputs(lead_time_days, service_level, on_hand,
                    unit_cost, ordering_cost, holding_cost_rate)

    z = z_score(service_level)

    # A. expected demand during lead time
    mu_l = float(np.sum(forecast[:lead_time_days]))

    # B. uncertainty during lead time (iid assumption: sigma * sqrt(L))
    sigma_d = max(float(residual_std), 0.0)
    sigma_l = sigma_d * math.sqrt(lead_time_days)
    safety_stock = z * sigma_l

    # C. reorder point
    reorder_point = mu_l + safety_stock

    # D. economic order quantity
    holding_cost_per_unit = float(unit_cost) * float(holding_cost_rate)
    if annual_demand > 0 and ordering_cost > 0 and holding_cost_per_unit > 0:
        eoq = math.sqrt(
            (2.0 * float(annual_demand) * float(ordering_cost))
            / holding_cost_per_unit
        )
    else:
        eoq = 0.0

    # E. recommended order quantity (never negative, only when below ROP)
    deficit = reorder_point - float(on_hand)
    if deficit <= 0:
        order_qty = 0                      # stock is above the reorder point
    else:
        order_qty = int(math.ceil(max(eoq, deficit)))

    avg_daily = float(np.mean(forecast)) if len(forecast) else 0.0
    days_of_cover = (float(on_hand) / avg_daily) if avg_daily > 0 else None

    # ---- status / priority / action ----------------------------------------
    if avg_daily <= 0:
        # no expected demand in the forecast window
        status = "Overstocked" if on_hand > 0 else "Healthy"
        priority = "Medium" if status == "Overstocked" else "None"
    elif on_hand < mu_l:
        status, priority = "Stockout Risk", "Critical"
    elif on_hand < reorder_point:
        status, priority = "Low Stock", "High"
    elif days_of_cover is not None and days_of_cover > overstock_days:
        status, priority = "Overstocked", "Medium"
    else:
        status, priority = "Healthy", "None"

    if status == "Stockout Risk":
        action = (f"URGENT: stock ({int(on_hand)} units) is below expected "
                  f"lead-time demand ({mu_l:.0f} units). Place a purchase order "
                  f"of {order_qty} units immediately and consider expediting.")
    elif status == "Low Stock":
        action = (f"Reorder now: {int(on_hand)} units on hand is at/below the "
                  f"reorder point ({reorder_point:.0f}). Order {order_qty} units "
                  f"to restore coverage.")
    elif status == "Overstocked" and avg_daily <= 0:
        action = (f"No forecast demand for this item right now, yet "
                  f"{int(on_hand)} units are on hand. Pause replenishment and "
                  f"review the listing.")
    elif status == "Overstocked":
        action = (f"Excess inventory: {int(on_hand)} units = {days_of_cover:.0f} "
                  f"days of cover (threshold {overstock_days:.0f}). Pause "
                  f"replenishment and consider a promotion to clear stock.")
    else:
        cover_txt = (f"{days_of_cover:.0f} days of cover"
                     if days_of_cover is not None else "no forecast demand")
        action = (f"Healthy: {int(on_hand)} units on hand "
                  f"({cover_txt}). No action required.")

    return {
        "z_score": round(z, 4),
        "lead_time_days": int(lead_time_days),
        "service_level": float(service_level),
        "mu_lead_time_demand": round(mu_l, 2),
        "residual_std_daily": round(sigma_d, 3),
        "sigma_lead_time": round(sigma_l, 2),
        "safety_stock": round(safety_stock, 2),
        "reorder_point": round(reorder_point, 2),
        "annual_demand": round(float(annual_demand), 1),
        "ordering_cost": float(ordering_cost),
        "unit_cost": float(unit_cost),
        "holding_cost_rate": float(holding_cost_rate),
        "holding_cost_per_unit": round(holding_cost_per_unit, 2),
        "eoq": round(eoq, 2),
        "on_hand": float(on_hand),
        "order_qty": order_qty,
        "avg_daily_forecast": round(avg_daily, 2),
        "days_of_cover": (round(days_of_cover, 1)
                          if days_of_cover is not None
                          and math.isfinite(days_of_cover) else None),
        "status": status,
        "priority": priority,
        "action": action,
        "assumptions": {
            "policy": "(Q, R) continuous review: order Q units when stock "
                      "falls below the reorder point R",
            "lead_time_demand": "mu_L = sum of daily forecasts over the lead time",
            "safety_stock": "SS = z x sigma_L, sigma_L = daily residual std x sqrt(lead time)",
            "reorder_point": "ROP = mu_L + SS",
            "eoq": "EOQ = sqrt( (2 x annual demand x ordering cost) / "
                   "(unit cost x holding cost rate) )",
            "order_qty": "Q = ceil( max(EOQ, ROP - on_hand) ) when on_hand < ROP, "
                         "otherwise 0 (no order)",
            "demand_uncertainty": "estimated from out-of-sample forecast "
                                  "residuals on the 28-day hold-out window",
            "future_promotions": "assumed none (future promotion calendar unknown)",
        },
    }


# --------------------------------------------------------------------------- #
# Batch recommendations for every store-product combination
# --------------------------------------------------------------------------- #
def build_recommendations(
    df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    residual_std_by_series: dict,
    residual_std_global: float,
    service_level: float = C.DEFAULT_SERVICE_LEVEL,
) -> pd.DataFrame:
    """Build the inventory recommendation table for all series."""
    records = []
    last_day = df["date"].max()

    for (store_id, item_id), g in df.groupby(["store_id", "item_id"]):
        fc = forecast_df[(forecast_df["store_id"] == store_id)
                         & (forecast_df["item_id"] == item_id)]
        if fc.empty:
            continue
        g = g.sort_values("date")
        latest = g.iloc[-1]

        forecast = fc["forecast_qty"].to_numpy(dtype=float)
        key = f"{store_id}_{item_id}"
        resid = residual_std_by_series.get(key, residual_std_global)

        # trailing 28-day actual demand as a stability check for annualisation
        recent = g.tail(28)
        annual_demand = float(np.mean(forecast)) * 365.0

        policy = compute_inventory_policy(
            forecast=forecast,
            residual_std=resid,
            on_hand=float(latest["stock_on_hand"]),
            lead_time_days=int(latest["supplier_lead_time_days"]),
            service_level=service_level,
            annual_demand=annual_demand,
            ordering_cost=float(latest["ordering_cost"]),
            unit_cost=float(latest["unit_cost"]),
            holding_cost_rate=float(latest["holding_cost_rate"]),
        )

        stockout_days_28 = int((recent["stockout_flag"] == 1).sum())
        records.append({
            "store_id": store_id,
            "item_id": item_id,
            "product_name": latest["product_name"],
            "category": latest["category"],
            "last_date": str(latest["date"].date()),
            "on_hand": policy["on_hand"],
            "supplier_lead_time_days": policy["lead_time_days"],
            "service_level": policy["service_level"],
            "z_score": policy["z_score"],
            "mu_lead_time_demand": policy["mu_lead_time_demand"],
            "sigma_lead_time": policy["sigma_lead_time"],
            "safety_stock": policy["safety_stock"],
            "reorder_point": policy["reorder_point"],
            "eoq": policy["eoq"],
            "annual_demand": policy["annual_demand"],
            "avg_daily_forecast": policy["avg_daily_forecast"],
            "days_of_cover": policy["days_of_cover"],
            "unit_cost": policy["unit_cost"],
            "ordering_cost": policy["ordering_cost"],
            "holding_cost_rate": policy["holding_cost_rate"],
            "order_qty": policy["order_qty"],
            "order_value": round(policy["order_qty"] * policy["unit_cost"], 2),
            "status": policy["status"],
            "priority": policy["priority"],
            "action": policy["action"],
            "stockout_days_last_28": stockout_days_28,
            "last_updated": str(last_day.date()),
        })

    recs = pd.DataFrame(records)
    if not recs.empty:
        prio_order = {"Critical": 0, "High": 1, "Medium": 2, "None": 3}
        recs["_p"] = recs["priority"].map(prio_order).fillna(9)
        recs = (recs.sort_values(["_p", "on_hand"])
                    .drop(columns="_p").reset_index(drop=True))
    return recs
