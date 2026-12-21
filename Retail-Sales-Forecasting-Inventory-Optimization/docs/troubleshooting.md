# Troubleshooting Guide

Common problems, **why** they happen, **how to fix** them, and how to **prevent** them.

---

## Installation

### `python: command not found` / `'python' is not recognized`

- **Reason:** Python not on PATH (common on Windows).
- **Fix:** use `py -3 -m venv .venv` (Windows) or `python3` (macOS/Linux).
- **Prevent:** install Python from python.org with "Add to PATH" enabled; always work inside a virtualenv.

### `error: externally-managed-environment` (Linux/macOS system Python)

- **Reason:** pip refuses to install into the OS Python (PEP 668).
- **Fix:** create a venv first: `python3 -m venv .venv && source .venv/bin/activate`.
- **Prevent:** never `pip install` as root/system; activate the project venv every session.

### Version conflicts / `ImportError: cannot import name ...`

- **Reason:** mixed global packages (e.g., old pandas with new streamlit).
- **Fix:** fresh venv + `pip install -r requirements.txt`.
- **Prevent:** one venv per project; pin via requirements.txt (shipped).

### `playwright: command not found` or browser missing

- **Reason:** Playwright not installed or Chromium not downloaded.
- **Fix:** `pip install -r requirements-dev.txt && python -m playwright install chromium`.
- **Prevent:** screenshots are optional — runtime needs only requirements.txt.

---

## Dataset & cleaning

### `Dataset is missing required column(s): ...`

- **Reason:** uploaded CSV lacks a required field.
- **Fix:** add the columns listed in the error (see `docs/dataset_documentation.md` §6) or download the cleaned dataset from Reports & Exports as a template.
- **Prevent:** export your data with the same schema the app documents on the upload card.

### `'date' column has N unparseable value(s)`

- **Reason:** mixed date formats (`31/99/2025`, empty cells).
- **Fix:** standardise to `YYYY-MM-DD` before upload.
- **Prevent:** export dates as ISO strings.

### Uploaded dataset cleans but charts look empty

- **Reason:** the active dataset switched to the upload, which may be small.
- **Fix:** use the radio *"Active dataset for analysis"* to switch back to the bundled synthetic dataset.
- **Prevent:** upload datasets with ≥ 60 days of history for meaningful charts.

### Rows removed and you don't know why

- **Reason:** cleaning is intentionally loud about every change.
- **Fix:** read `outputs/reports/data_quality_report.md` (or the "What was changed and why" table in Dataset Management) — each step lists affected-row counts.
- **Prevent:** fix duplicates/negatives at the source system before export.

---

## Pipeline / model

### `PIPELINE FAILED: Not enough training rows after the chronological split`

- **Reason:** dataset shorter than `TEST_DAYS + feature cold-start` (~45+ days).
- **Fix:** provide ≥ 90 days of history (bundled data has 720).
- **Prevent:** check `date.nunique()` before training.

### `ValueError: Insufficient history (<14 days) to build features`

- **Reason:** a series is too short for lag_14.
- **Fix:** the pipeline skips such series with a warning — add more history or remove the series.
- **Prevent:** keep a minimum of 30 days per store-product series.

### Forecasts look flat / constant for some products

- **Reason:** those products are classified **intermittent** (P0 ≥ 0.4) and use the Croston/SBA constant-rate forecast by design.
- **Fix:** nothing is broken — check the `method` column in `forecast_next30.csv` or the badge on the forecasting page.
- **Prevent:** n/a — documented behaviour (`docs/forecasting_methodology.md` §3.3).

### Model metrics look "too good" or "too bad"

- **Reason:** metrics are computed on **synthetic** data with a single 28-day hold-out.
- **Fix:** read them comparatively (model vs seasonal naive), not absolutely.
- **Prevent:** for real data, add rolling-origin backtests (future improvement).

### `Killed` / out-of-memory while training

- **Reason:** RAM limits with very large uploads or huge `n_estimators`.
- **Fix:** reduce rows (date range) or edit `RF_PARAMS` in `src/config.py`.
- **Prevent:** the bundled dataset trains comfortably in < 1 GB RAM.

---

## Dashboard

### Blank page / "Session error" in the browser

- **Reason:** server died or port busy.
- **Fix:** restart `streamlit run app/streamlit_app.py`; if the port is taken use `--server.port 8502`.
- **Prevent:** one Streamlit process at a time; check the terminal for tracebacks (app errors print there).

### App says "First run detected - building the pipeline"

- **Reason:** artifacts (`data/processed`, `models`, `outputs`) are missing — normal on a fresh clone.
- **Fix:** wait ~2–3 minutes (or run `python main.py` beforehand).
- **Prevent:** ship artifacts with the ZIP (they are included) or run the pipeline once after cloning.

### Charts don't appear in the in-app preview iframe

- **Reason:** the Arena workspace preview sandbox has no network access for external assets; this app uses only inline/first-party assets so it renders — if a viewer degrades, open the file/server directly in a browser.
- **Fix:** use `streamlit run` + a normal browser for the full experience.
- **Prevent:** keep everything self-contained (no CDNs) — already the case in this project.

### Screenshot script times out waiting for a selector

- **Reason:** app not running on that port, or Streamlit still loading.
- **Fix:** confirm `curl http://localhost:8501` returns 200, wait for full load, rerun `python scripts/capture_screenshots.py --port 8501`.
- **Prevent:** start the app first; the script prints the URL it opens.

### Screenshot shows only the top of a long page

- **Reason:** Streamlit scrolls inside `stMain`, not the window.
- **Fix:** already handled — the script measures `[data-testid=stMain]` scrollHeight and grows the viewport (see `capture_full_page()`).
- **Prevent:** keep that helper if you add new pages.

### Metric values truncated (e.g. `₹254,747…`)

- **Reason:** long numbers overflow the metric card.
- **Fix:** already handled — `fmt_inr()` formats crores/lakhs; keep metric values ≤ 10 characters.
- **Prevent:** prefer `₹25.47 Cr` style formatting for large INR values.

---

## Tests

### `pytest: command not found`

- **Reason:** pytest installed outside the active venv.
- **Fix:** activate the venv, `pip install -r requirements.txt`.
- **Prevent:** run tests via `python -m pytest -q`.

### Tests fail with "pipeline artifacts not built yet"

- **Reason:** export tests skip when `outputs/` is empty.
- **Fix:** `python main.py` once, then rerun `pytest -q`.
- **Prevent:** include outputs/ in the ZIP (done).

### AppTest: `navigation radio not found`

- **Reason:** sidebar structure changed (renamed `NAV_SECTIONS`).
- **Fix:** keep the sidebar radio as the first radio in `app/streamlit_app.py`, or update `tests/test_app.py::_nav_radio`.
- **Prevent:** add a section → add a test param (the suite parametrises over `C.NAV_SECTIONS`).

---

## Git / GitHub

### `remote contains work you do not have` / rejected push

- **Reason:** README or .gitignore committed on GitHub first.
- **Fix:** `git pull --rebase origin main` then push (or `git push -f` only for your own fresh repo).
- **Prevent:** create the empty repo, push early and often.

### Repo too large (model ≈ 50 MB)

- **Reason:** `models/rf_regressor.joblib` is a real trained artifact.
- **Fix:** add `models/*.joblib` to `.gitignore` and let users regenerate with `python main.py` (recommended), or use Git LFS.
- **Prevent:** commit code + data + reports; treat large binaries as regenerable.

### Secrets committed

- **Reason:** none expected — this project has no secrets/keys.
- **Fix:** if you add any, rotate them and remove from history.
- **Prevent:** `.gitignore` already excludes `.env` and `.streamlit/secrets.toml`.
