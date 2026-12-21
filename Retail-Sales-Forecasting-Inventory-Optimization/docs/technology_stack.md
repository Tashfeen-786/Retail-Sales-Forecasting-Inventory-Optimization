# Technology Stack — Rationale

| Technology | Version used | Role in this project | Why chosen |
|---|---|---|---|
| **Python** | 3.12.8 target (pinned in `.python-version`) | everything | the default language of data science; largest ecosystem; beginner-readable |
| **Pandas** | ≥ 2.2, < 3.0 | loading, cleaning, grouping, time features | industry-standard tabular engine; `.groupby().shift().rolling()` makes leakage-safe features one-liners |
| **NumPy** | ≥ 1.26 | vector maths, Poisson/log-normal simulation, metrics | fast array ops under pandas/scikit-learn |
| **Scikit-learn** | == 1.6.1 (matches the bundled serialized model) | `RandomForestRegressor`, train/test utilities | robust, well-documented, no GPU needed; trees handle mixed scales and interactions without heavy tuning |
| **SciPy** | ≥ 1.11 | `norm.ppf` service-level z-scores | the canonical implementation of the inverse normal CDF |
| **Matplotlib + Seaborn** | ≥ 3.8 / 0.13 | static publication charts in `images/graphs/` | full control of titles/labels/legends; headless `Agg` backend for CI-friendly rendering |
| **Plotly** | ≥ 5.18 | interactive dashboard charts | hover tooltips and zooming for exploratory UX inside Streamlit |
| **Streamlit** | ≥ 1.32, < 2.0 | the application | fastest path from Python to a professional multi-page dashboard; no frontend code needed |
| **Joblib** | ≥ 1.3 | model persistence (`rf_regressor.joblib`) | one-line save/load of sklearn estimators + metadata dictionaries |
| **Pytest** | ≥ 8.0 | 71 defined test cases (56 non-UI + 15 Streamlit AppTest) | fixtures + parametrisation; `streamlit.testing.v1.AppTest` gives real app startup tests |
| **Playwright** | ≥ 1.40 (dev) | automated screenshots | headless Chromium captures genuine UI proof without manual work |

## Deliberately NOT used

| Excluded | Reason |
|---|---|
| Deep learning (LSTM/Transformers) | unnecessary for the dataset size; harder to explain in interviews; violates the beginner-friendly requirement |
| GPU / CUDA | no workload needs it |
| XGBoost / LightGBM | Random Forest already beats the baseline here; extra native deps hurt installability |
| Prophet / ARIMA per series | 84 series × fitting cost; Croston covers intermittency, RF covers the rest |
| Cloud APIs, paid services, MLOps platforms | project must run offline from a ZIP |
| Databases | CSV files keep the pipeline transparent and reproducible |
| Auth / live deployment pages | out of scope per project rules |

## Dependency compatibility target

```
Python 3.12.8 target · pandas 2.2+ · numpy 1.26+ · scikit-learn 1.6.1 · scipy 1.11+
matplotlib 3.8+ · seaborn 0.13+ · plotly 5.18+ · streamlit 1.32+
joblib 1.3+ · pytest 8.0+ · playwright (Chromium headless, optional)
```

`requirements.txt` is the source of truth for compatible version ranges. Scikit-learn is pinned to 1.6.1 because the bundled Random Forest model was serialized with that version; Pandas is held at 2.2 or newer because the feature pipeline uses `include_groups=False`.
