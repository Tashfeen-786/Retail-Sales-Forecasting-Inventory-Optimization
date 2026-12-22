#!/usr/bin/env python3
"""
Automated application screenshots via Playwright.

Starts nothing itself - assume the dashboard is already running:

    streamlit run app/streamlit_app.py --server.port 8501

Then run:

    python scripts/capture_screenshots.py            # default port 8501
    python scripts/capture_screenshots.py --port 8501 --base-url http://localhost:8501

Captures genuine screenshots of the functioning app into images/screenshots/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOTS = ROOT / "images" / "screenshots"
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402

NAV = C.NAV_SECTIONS

# filename -> (section, anchor-id or None, wait seconds, tab label or None)
CAPTURES: list[tuple[str, str, str | None, float, str | None]] = [
    ("01_dashboard_overview.png",        "Overview Dashboard",     None,                     3.5, None),
    ("02_dataset_preview.png",           "Dataset Management",     "anchor_dataset_preview", 2.5, None),
    ("03_preprocessing_results.png",     "Dataset Management",     "anchor_data_quality",    2.5, None),
    ("04_sales_trend.png",               "Sales Analysis",         "anchor_sales_trend",     3.0, None),
    ("05_category_analysis.png",         "Sales Analysis",         "anchor_category",        3.0, "Categories"),
    ("06_product_analysis.png",          "Sales Analysis",         "anchor_products",        3.0, "Products"),
    ("07_forecasting_interface.png",     "Demand Forecasting",     None,                     4.0, None),
    ("08_actual_vs_predicted.png",       "Demand Forecasting",     "anchor_actual_vs_predicted", 3.0, None),
    ("09_forecast_results.png",          "Demand Forecasting",     "anchor_forecast_results",    3.0, None),
    ("10_inventory_optimization.png",    "Inventory Optimization", None,                     4.0, None),
    ("11_reorder_alerts.png",            "Reorder Alerts",         None,                     3.0, None),
    ("12_low_stock_alerts.png",          "Reorder Alerts",         "anchor_low_stock",       3.0, "Low stock"),
    ("13_reports_page.png",              "Reports & Exports",      None,                     3.0, None),
    ("14_project_information.png",       "Project Information",    None,                     2.5, None),
]


def _content_height(page) -> int:
    """Streamlit scrolls inside [data-testid=stMain] - measure that."""
    h = page.evaluate(
        """() => {
            const m = document.querySelector('[data-testid="stMain"]');
            const c = document.querySelector('[data-testid="stAppViewContainer"]');
            const target = (m && m.scrollHeight > 900) ? m : c;
            return Math.max(target ? target.scrollHeight : 0,
                            document.documentElement.scrollHeight, 900);
        }"""
    )
    return int(min(max(h, 900), 6000))


def capture_full_page(page, target: Path) -> None:
    """Grow the viewport to fit the whole Streamlit content, then restore."""
    h1 = _content_height(page)
    page.set_viewport_size({"width": 1440, "height": h1})
    time.sleep(1.0)
    h2 = _content_height(page)
    if abs(h2 - h1) > 50:
        page.set_viewport_size({"width": 1440, "height": h2})
        time.sleep(0.8)
    page.screenshot(path=str(target))
    page.set_viewport_size({"width": 1440, "height": 900})
    time.sleep(0.5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capture app screenshots")
    p.add_argument("--base-url", default=None,
                   help="e.g. http://localhost:8501")
    p.add_argument("--port", type=int, default=8501)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    base_url = args.base_url or f"http://localhost:{args.port}"
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)

    from playwright.sync_api import sync_playwright

    failures: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900},
                                device_scale_factor=1)
        page.set_default_timeout(45_000)

        print(f"Opening {base_url} ...")
        page.goto(base_url, wait_until="networkidle")
        # wait for the Streamlit app to render the sidebar navigation
        page.wait_for_selector('[data-testid="stRadio"]', timeout=45_000)
        time.sleep(3)

        current_section = None
        for filename, section, anchor_id, wait_s, tab_label in CAPTURES:
            try:
                if section != current_section:
                    label = (page.locator('[data-testid="stSidebar"] label')
                             .filter(has_text=section).first)
                    label.click()
                    # wait until the page title matches the section
                    page.wait_for_selector(
                        f'h1:has-text("{section}")', timeout=30_000)
                    current_section = section
                    time.sleep(wait_s)
                else:
                    time.sleep(1.0)

                # open the right tab first (tab content is hidden otherwise)
                if tab_label:
                    tab = (page.locator('[role="tab"]')
                           .filter(has_text=tab_label).first)
                    tab.click()
                    time.sleep(2.0)

                target = SCREENSHOTS / filename
                if anchor_id:
                    # JS scroll: anchor divs have zero height, so Playwright's
                    # actionability checks would reject them
                    scrolled = page.evaluate(
                        "id => { const el = document.getElementById(id);"
                        " if (!el) return false;"
                        " el.scrollIntoView({block: 'start'}); return true; }",
                        anchor_id)
                    if not scrolled:
                        raise RuntimeError(f"anchor #{anchor_id} not found")
                    time.sleep(max(wait_s - 1.0, 1.5))
                    page.screenshot(path=str(target))   # viewport at anchor
                else:
                    capture_full_page(page, target)

                size_kb = target.stat().st_size / 1024
                print(f"  ✅ {filename:34s} ({size_kb:7.1f} KB)")
                if size_kb < 20:
                    failures.append(f"{filename} suspiciously small "
                                    f"({size_kb:.1f} KB)")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{filename}: {type(exc).__name__}: {exc}")
                print(f"  ❌ {filename}: {exc}")

        browser.close()

    captured = sorted(p.name for p in SCREENSHOTS.glob("*.png"))
    print(f"\n{len(captured)} screenshot(s) in {SCREENSHOTS}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(" -", f)
        return 1
    print("All screenshots captured successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
