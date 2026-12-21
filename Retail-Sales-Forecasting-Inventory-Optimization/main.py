#!/usr/bin/env python3
"""
Retail Sales Forecasting & Inventory Optimization System - pipeline runner.

Usage:
    python main.py                 # run the full pipeline (uses cached data)
    python main.py --regenerate    # re-simulate the synthetic dataset first
    python main.py --seed 7        # different simulation seed
    python main.py --no-graphs     # skip images/graphs generation

After the pipeline finishes, launch the dashboard with:
    streamlit run app/streamlit_app.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config as C  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the retail forecasting + inventory pipeline.")
    p.add_argument("--regenerate", action="store_true",
                   help="re-generate the synthetic dataset before running")
    p.add_argument("--seed", type=int, default=C.RANDOM_SEED,
                   help="random seed for dataset generation (default: "
                        f"{C.RANDOM_SEED})")
    p.add_argument("--no-graphs", action="store_true",
                   help="skip static chart generation")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    print("=" * 72)
    print("Retail Sales Forecasting & Inventory Optimization System")
    print("Pipeline: data -> cleaning -> EDA -> model -> forecast -> inventory")
    print("=" * 72)
    try:
        run_pipeline(regenerate=args.regenerate, seed=args.seed,
                     save_graphs=not args.no_graphs)
    except Exception as exc:  # surface a clear error to the user
        print(f"\nPIPELINE FAILED: {type(exc).__name__}: {exc}")
        return 1
    print("Next step:  streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
