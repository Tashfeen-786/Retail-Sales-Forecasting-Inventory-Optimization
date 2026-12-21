"""Application startup tests using Streamlit's AppTest.

Verifies that the app launches without exceptions and that every navigation
section loads with its expected title.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app" / "streamlit_app.py"

from src import config as C  # noqa: E402


@pytest.fixture(scope="module")
def app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    return at


def _nav_radio(at: AppTest):
    for radio in at.radio:
        if list(radio.options) == C.NAV_SECTIONS:
            return radio
    raise AssertionError("navigation radio not found in the app")


def test_app_starts_without_exception(app):
    assert not app.exception, f"app raised: {app.exception}"
    assert len(app.title) > 0


def test_no_personal_attribution_is_rendered(app):
    visible_markdown = " ".join(m.value for m in app.markdown if isinstance(m.value, str))
    assert all("Author" not in m.value for m in app.markdown if isinstance(m.value, str))
    assert not any("author" in name.lower() for name in vars(C))


@pytest.mark.parametrize("section", C.NAV_SECTIONS)
def test_every_section_loads(app, section):
    _nav_radio(app).set_value(section)
    app.run()
    assert not app.exception, f"{section} raised: {app.exception}"
    assert app.title[0].value == section, (
        f"expected title '{section}', got '{app.title[0].value}'")


def test_overview_shows_kpis(app):
    _nav_radio(app).set_value("Overview Dashboard")
    app.run()
    labels = [m.label for m in app.metric]
    assert "Total revenue" in labels
    assert "Units sold" in labels


def test_forecasting_section_has_metrics(app):
    _nav_radio(app).set_value("Demand Forecasting")
    app.run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert any("MAE" in lbl for lbl in labels)
    assert any("MASE" in lbl for lbl in labels)


def test_inventory_section_has_recommendation_metrics(app):
    _nav_radio(app).set_value("Inventory Optimization")
    app.run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    for expected in ["Safety stock", "Reorder point", "EOQ",
                     "Recommended order"]:
        assert expected in labels, f"missing metric: {expected}"


def test_alerts_section_lists_priorities(app):
    _nav_radio(app).set_value("Reorder Alerts")
    app.run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert any("Stock-out risk" in lbl for lbl in labels)
    assert any("Overstocked" in lbl for lbl in labels)


def _download_labels(node) -> list[str]:
    """Collect labels of DownloadButton elements anywhere in the element tree."""
    labels: list[str] = []
    children = getattr(node, "children", None)
    if children:
        for child in children.values():
            if type(child).__name__ == "DownloadButton":
                labels.append(getattr(child, "label", ""))
            labels.extend(_download_labels(child))
    return labels


def test_reports_section_offers_downloads(app):
    _nav_radio(app).set_value("Reports & Exports")
    app.run()
    assert not app.exception
    labels = _download_labels(app._tree)
    assert any("forecast_next30.csv" in b for b in labels)
    assert any("inventory_recommendations.csv" in b for b in labels)
    assert any("business_insights_report.md" in b for b in labels)
