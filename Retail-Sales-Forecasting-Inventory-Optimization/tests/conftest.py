"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_toy_dataset(n_days: int = 200, stores=("S01", "S02"),
                     items=("I01", "I02"), seed: int = 7) -> pd.DataFrame:
    """Small deterministic dataset for fast unit tests."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for s, store in enumerate(stores):
        for i, item in enumerate(items):
            base = 20 + 10 * i + 5 * s
            for d, date in enumerate(dates):
                qty = max(0, int(base
                                 + 8 * np.sin(2 * np.pi * d / 7)
                                 + rng.normal(0, 3)))
                rows.append({
                    "date": date,
                    "store_id": store,
                    "item_id": item,
                    "product_name": f"Product {item}",
                    "category": "Grocery",
                    "price": 100.0,
                    "qty_sold": qty,
                    "stock_on_hand": 500,
                    "stockout_flag": 0,
                    "on_promo": int(rng.random() < 0.1),
                    "discount_pct": 20 if rng.random() < 0.1 else 0,
                    "supplier_lead_time_days": 5,
                    "unit_cost": 70.0,
                    "ordering_cost": 500.0,
                    "holding_cost_rate": 0.22,
                })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def toy_df() -> pd.DataFrame:
    return make_toy_dataset()


@pytest.fixture(scope="session")
def short_generated_df():
    """A short run of the real synthetic generator (fast)."""
    from src.data.generate_dataset import generate_retail_dataset
    return generate_retail_dataset(start="2025-06-01", end="2025-08-31",
                                   seed=42)
