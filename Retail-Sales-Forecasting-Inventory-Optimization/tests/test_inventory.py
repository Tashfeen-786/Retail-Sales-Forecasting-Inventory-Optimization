"""Inventory optimisation tests: formulas, validation, policies."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.inventory.optimizer import (
    build_recommendations,
    compute_inventory_policy,
    validate_inputs,
    z_score,
)


# --------------------------------------------------------------------------- #
# z-scores
# --------------------------------------------------------------------------- #
def test_z_score_common_service_levels():
    assert z_score(0.95) == pytest.approx(1.6449, abs=1e-3)
    assert z_score(0.99) == pytest.approx(2.3263, abs=1e-3)
    assert z_score(0.50) == pytest.approx(0.0, abs=1e-6)


def test_z_score_invalid_service_level():
    with pytest.raises(ValueError):
        z_score(1.0)
    with pytest.raises(ValueError):
        z_score(0.0)
    with pytest.raises(ValueError):
        z_score(1.5)


# --------------------------------------------------------------------------- #
# Core formulas (hand-computed expectations)
# --------------------------------------------------------------------------- #
def test_safety_stock_and_reorder_point():
    forecast = np.full(10, 20.0)          # 20 units/day
    policy = compute_inventory_policy(
        forecast=forecast, residual_std=10.0, on_hand=50,
        lead_time_days=5, service_level=0.95,
        annual_demand=7300, ordering_cost=500,
        unit_cost=100, holding_cost_rate=0.2)
    # mu_L = 20 * 5 = 100
    assert policy["mu_lead_time_demand"] == pytest.approx(100.0)
    # sigma_L = 10 * sqrt(5) = 22.36
    assert policy["sigma_lead_time"] == pytest.approx(10 * math.sqrt(5), abs=0.05)
    # SS = 1.6449 * 22.36 = 36.78
    assert policy["safety_stock"] == pytest.approx(
        1.6449 * 10 * math.sqrt(5), abs=0.1)
    # ROP = 100 + 36.78 = 136.78
    assert policy["reorder_point"] == pytest.approx(
        100 + 1.6449 * 10 * math.sqrt(5), abs=0.1)


def test_eoq_hand_computed():
    # EOQ = sqrt(2*10000*500 / (100*0.2)) = sqrt(500000) = 707.106...
    policy = compute_inventory_policy(
        forecast=np.full(10, 30.0), residual_std=5.0, on_hand=10,
        lead_time_days=5, service_level=0.95,
        annual_demand=10000, ordering_cost=500,
        unit_cost=100, holding_cost_rate=0.2)
    # (policy returns EOQ rounded to 2 decimals)
    assert policy["eoq"] == pytest.approx(math.sqrt(500000), abs=0.01)
    assert policy["holding_cost_per_unit"] == pytest.approx(20.0)


def test_order_quantity_rules():
    base = dict(forecast=np.full(10, 20.0), residual_std=10.0,
                lead_time_days=5, service_level=0.95,
                annual_demand=7300, ordering_cost=500,
                unit_cost=100, holding_cost_rate=0.2)

    # on-hand far above ROP -> no order
    p_above = compute_inventory_policy(on_hand=100000, **base)
    assert p_above["order_qty"] == 0
    assert p_above["status"] in ("Healthy", "Overstocked")

    # on-hand below ROP -> order at least the deficit, at least the EOQ
    p_below = compute_inventory_policy(on_hand=0, **base)
    assert p_below["order_qty"] >= math.ceil(p_below["reorder_point"])
    assert p_below["order_qty"] >= math.ceil(p_below["eoq"])


def test_status_classification():
    base = dict(forecast=np.full(10, 20.0), residual_std=10.0,
                lead_time_days=5, service_level=0.95,
                annual_demand=7300, ordering_cost=500,
                unit_cost=100, holding_cost_rate=0.2)

    # below lead-time demand -> critical stock-out risk
    p_crit = compute_inventory_policy(on_hand=10, **base)
    assert p_crit["status"] == "Stockout Risk"
    assert p_crit["priority"] == "Critical"

    # between mu_L and ROP -> low stock
    p_low = compute_inventory_policy(on_hand=110, **base)
    assert p_low["status"] == "Low Stock"
    assert p_low["priority"] == "High"

    # healthy band just under 60 days of cover
    p_ok = compute_inventory_policy(on_hand=800, **base)   # 40 days cover
    assert p_ok["status"] == "Healthy"

    # far above 60 days of cover -> overstocked
    p_over = compute_inventory_policy(on_hand=2000, **base)  # 100 days cover
    assert p_over["status"] == "Overstocked"
    assert p_over["priority"] == "Medium"


def test_zero_demand_series_no_silly_order():
    policy = compute_inventory_policy(
        forecast=np.zeros(10), residual_std=0.0, on_hand=25,
        lead_time_days=5, service_level=0.95,
        annual_demand=0, ordering_cost=500,
        unit_cost=100, holding_cost_rate=0.2)
    assert policy["order_qty"] == 0
    assert policy["status"] in ("Overstocked", "Healthy")


# --------------------------------------------------------------------------- #
# Invalid inputs
# --------------------------------------------------------------------------- #
def test_validate_inputs_raises():
    with pytest.raises(ValueError):
        validate_inputs(lead_time_days=0, service_level=0.95, on_hand=10,
                        unit_cost=1, ordering_cost=1, holding_cost_rate=0.2)
    with pytest.raises(ValueError):
        validate_inputs(lead_time_days=5, service_level=1.2, on_hand=10,
                        unit_cost=1, ordering_cost=1, holding_cost_rate=0.2)
    with pytest.raises(ValueError):
        validate_inputs(lead_time_days=5, service_level=0.95, on_hand=-1,
                        unit_cost=1, ordering_cost=1, holding_cost_rate=0.2)
    with pytest.raises(ValueError):
        validate_inputs(lead_time_days=5, service_level=0.95, on_hand=10,
                        unit_cost=-5, ordering_cost=1, holding_cost_rate=0.2)
    with pytest.raises(ValueError):
        validate_inputs(lead_time_days=5, service_level=0.95, on_hand=10,
                        unit_cost=1, ordering_cost=1, holding_cost_rate=0)


def test_lead_time_longer_than_forecast_raises():
    with pytest.raises(ValueError, match="shorter than the lead time"):
        compute_inventory_policy(
            forecast=np.full(3, 10.0), residual_std=1.0, on_hand=0,
            lead_time_days=10, service_level=0.95,
            annual_demand=1000, ordering_cost=100,
            unit_cost=10, holding_cost_rate=0.2)


def test_lead_time_beyond_max_raises():
    with pytest.raises(ValueError, match="forecast horizon"):
        validate_inputs(lead_time_days=C.MAX_LEAD_TIME_DAYS + 1,
                        service_level=0.95, on_hand=1,
                        unit_cost=1, ordering_cost=1, holding_cost_rate=0.2)


# --------------------------------------------------------------------------- #
# Batch recommendations
# --------------------------------------------------------------------------- #
def test_build_recommendations_columns_and_rules(toy_df):
    fc = pd.DataFrame({
        "date": pd.date_range("2025-07-20", periods=30, freq="D").tolist() * 4,
        "store_id": ["S01"] * 30 + ["S01"] * 30 + ["S02"] * 30 + ["S02"] * 30,
        "item_id": ["I01"] * 30 + ["I02"] * 30 + ["I01"] * 30 + ["I02"] * 30,
        "product_name": ["Product I01"] * 60 + ["Product I02"] * 60,
        "category": ["Grocery"] * 120,
        "forecast_qty": [20.0] * 120,
        "method": ["Random Forest (recursive)"] * 120,
    })
    recs = build_recommendations(
        df=toy_df, forecast_df=fc,
        residual_std_by_series={}, residual_std_global=5.0,
        service_level=0.95)
    required = {"store_id", "item_id", "safety_stock", "reorder_point",
                "eoq", "order_qty", "status", "priority", "action",
                "order_value"}
    assert required.issubset(set(recs.columns))
    assert len(recs) == toy_df.groupby(["store_id", "item_id"]).ngroups
    assert (recs["order_qty"] >= 0).all()
    assert (recs["safety_stock"] >= 0).all()
    assert set(recs["priority"]) <= {"Critical", "High", "Medium", "None"}
    assert recs["action"].str.len().min() > 10
