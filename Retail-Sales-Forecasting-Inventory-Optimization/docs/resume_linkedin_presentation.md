# Resume, LinkedIn & Interview Presentation

All claims below match the implemented project and its actual outputs.

---

## 1. Resume — 3 bullet points

- **Built an end-to-end retail demand-forecasting & inventory-optimization pipeline** (Python, pandas, scikit-learn, Streamlit) that simulates 60,480 store-product-day records, engineers leakage-safe lag/rolling features and trains a Random Forest + Croston/SBA hybrid; achieved **MASE 0.722 vs 1.019** for a seasonal-naive baseline on a 28-day chronological hold-out.

- **Translated forecasts into supply-chain decisions** — implemented safety stock (`z·σ√L`), reorder point, EOQ and order-quantity logic with adjustable service levels; produced prioritised stock-out/overstock alerts for **84 store-product combinations** and an interactive 8-section dashboard with CSV upload, validation and one-click report exports.

- **Delivered production-style quality**: **71 defined pytest cases** (56 non-UI plus 15 Streamlit AppTest startup/navigation cases), automated **Playwright screenshot capture**,10 analytical charts and full documentation (architecture, methodology, troubleshooting, GitHub guide) — everything reproducible from a single `python main.py`.

**Skills line:** `Python · pandas · NumPy · scikit-learn · Time-series forecasting · Random Forest · Croston/SBA · Inventory optimization (SS/ROP/EOQ) · Streamlit · Matplotlib/Seaborn/Plotly · Pytest · Playwright`

---

## 2. LinkedIn project description (post format)

**📦 Retail Sales Forecasting & Inventory Optimization System**

Every retailer fights the same battle: stock-outs on one side, dead stock on the other. I built a complete data-science system that forecasts demand and converts those forecasts into ordering decisions.

🔧 **What it does**
→ Simulates 2 years of multi-store retail sales (60,480 records, seeded & reproducible)
→ Cleans & validates data with a full audit trail, runs EDA (trends, promo lift, intermittency)
→ Trains a Random Forest forecaster with lag/rolling features + a seasonal-naive baseline
→ Handles zero-heavy products with Croston/SBA (12 intermittent series)
→ Converts forecasts into safety stock, reorder points, EOQ & order quantities
→ Delivers prioritised reorder alerts through an 8-section Streamlit dashboard

📊 **Results (synthetic data, 28-day hold-out)**
→ Hybrid model MASE **0.722** (beats "same day last week" baseline of 1.019)
→ 19 critical stock-out risks, 3 overstock flags, ₹18.4 L recommended purchase value
→ 71 defined automated test cases included · 10 analytical charts · 14 auto-captured screenshots

🛠 **Stack:** Python · pandas · scikit-learn · SciPy · Plotly · Streamlit · Pytest · Playwright

⚠️ The dataset is clearly labelled SYNTHETIC — the project demonstrates the full workflow without any real retailer connection.

**#DataScience #MachineLearning #Forecasting #InventoryOptimization #SupplyChain #Streamlit #Python**

---

## 3. Explain it to HR (non-technical, ~45 seconds)

> "I built a system that looks at a shop's past sales and predicts how much of each product will sell next. Based on that prediction, it tells the shopkeeper exactly when to place a replenishment order and how many units to buy — so the shop neither runs out of stock nor ends up with unsold goods piling up. It includes a dashboard where you can see sales trends, forecasts, and a prioritised list of products that need reordering. The data is simulated so the whole thing runs on anyone's laptop, and everything — tests, reports, screenshots — is generated automatically to prove it works."

## 4. Explain it to a technical interviewer

> "The pipeline starts with a seeded simulation of 3 stores × 28 SKUs × 720 days, including promotions, seasonality, supplier lead times and stock-out censoring. I clean it with an audited transformation layer, then engineer leakage-safe features — lags 1/7/14, rolling means and stds shifted by one day, plus calendar and promo flags — built per store-product series.
>
> Modelling uses a **chronological split**: the last 28 days are held out, never shuffled. The main model is a global Random Forest; a seasonal-naive (lag-7) baseline gives the MASE scale, and zero-heavy series (P0 ≥ 0.4) are routed to **Croston/SBA** because trees over-predict zeros. The hybrid reaches MASE 0.722 against the baseline's 1.019.
>
> Forecasts feed an inventory layer: lead-time demand from the forecast, safety stock `z·σ√L` with σ from hold-out residuals, ROP = μL + SS, EOQ from annual demand/ordering/holding costs, and `Q = max(EOQ, ROP − on_hand)` only below the ROP. Users can change stock, lead time, service level and cost inputs live in Streamlit. The suite defines 71 cases including AppTest-based navigation checks; screenshots are captured with Playwright."

## 5. Common interview questions & strong answers

**Q1. What is the objective of your project?**
To predict item-level daily demand from historical sales and translate those predictions into optimal replenishment decisions — right stock, right time — reducing both stock-outs and excess inventory.

**Q2. What real-world problem does it solve?**
Poor demand planning in retail: lost sales from empty shelves and locked-up working capital from overstock. The system quantifies both with reorder points and days-of-cover alerts.

**Q3. What data did you use?**
A clearly labelled synthetic dataset — 60,480 rows of date, store, product, price, quantity sold, stock on hand, stock-out flag, promotion and supply-chain cost fields — simulated with seasonality, trends, promotions and stock-out events because no real company data was available.

**Q4. Which model did you use and why?**
A Random Forest regressor: robust to noisy retail data, handles non-linear weekday/seasonal effects and needs little tuning. I compared it to a seasonal-naive baseline (reported via MASE) and added Croston/SBA for intermittent products where tree models fail.

**Q5. How did you avoid data leakage?**
Chronological train/test split (never shuffled), rolling features shifted by one day, lags strictly in the past, and future promotion flags assumed zero — all enforced by unit tests.

**Q6. How does the inventory optimisation work?**
Expected lead-time demand comes from the forecast; safety stock = z × σ√L; reorder point = μL + SS; EOQ = √(2DK/H); order quantity = max(EOQ, ROP − on-hand) when below ROP, else zero.

**Q7. Which evaluation metrics?**
MAE and RMSE in units/day, plus MASE against the seasonal-naive baseline — MASE 0.722 means the model beats "same day last week" by ~28 %.

**Q8. What challenges did you face?**
Handling censored demand on stock-out days (train on uncensored rows only), preventing leakage in rolling features, and making zero-heavy series forecastable (Croston/SBA routing). Each was solved with a test.

**Q9. How would you improve it?**
Rolling-origin backtesting, holiday/promotion regressors, probabilistic (quantile) forecasts for statistically grounded safety stock, drift monitoring with retraining triggers, and ERP integration for automated POs.

**Q10. Explain it to a non-technical person.**
"It analyses past sales to predict future demand and tells the business exactly how much stock to keep and when to reorder — so they don't lose sales to stock-outs or cash to unsold goods."

## 6. Key skills demonstrated

| Category | Skills |
|---|---|
| Data engineering | schema validation, cleaning with audit trails, time-series feature engineering, leakage control |
| Machine learning | Random Forest regression, baseline benchmarking, MASE/MAE/RMSE, intermittent-demand methods (Croston/SBA) |
| Inventory science | safety stock, reorder point, EOQ, service levels, days-of-cover, (Q,R) policy |
| Analytics | EDA, promo-lift measurement, demand variability/intermittency classification |
| Engineering | modular package design, config-driven pipeline, joblib persistence, CLI flags |
| Quality | 71 defined pytest cases incl. AppTest, reproducible seed, honest reporting |
| Visualisation | Seaborn static charts, Plotly interactive figures, professional Streamlit UI |
| Proof of work | Playwright automation, Markdown reports, complete documentation set |

## 7. Practical business outcomes supported by the implementation

- **Stock-out prevention** — 19 currently-critical combinations surfaced *before* they run dry, with exact order quantities.
- **Working-capital discipline** — EOQ sizing + 3-overstock flags with "pause replenishment" actions; ₹18.4 L total recommended purchase value is quantified, not guessed.
- **Promotion insight** — measured **+28.3 %** uplift on promotional days supports discount decisions.
- **Planner productivity** — one dashboard ranks all 84 series by priority with a concrete action per row and one-click CSV exports for purchasing teams.
- **Decision transparency** — every recommendation prints its assumptions and formulas (service level, σ, lead time, costs).

*(Keep claims tied to regenerated outputs: `outputs/reports/business_insights_report.md`.)*
