# DataPulse Analytics Platform

A multi-domain analytics suite demonstrating advanced analytics, ML/predictive modeling, and executive-level data storytelling across three verticals.

## Applications

| App | Domain | Focus |
|-----|--------|-------|
| [Retail Fulfillment](./retail_fulfillment/) | E-Commerce | Last-mile delivery speed & customer satisfaction |
| [NFL Analytics](./nfl_analytics/) | Sports | Team & player performance, win probability |
| [Credit Risk](./credit_risk/) | Financial | Default prediction, portfolio risk & stress testing |

---

## Quick Start

### 1. Install Python 3.12+
Download from [python.org](https://www.python.org/downloads/). Check **"Add Python to PATH"** during install.

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download datasets (see per-app README for details)

**Retail Fulfillment** — [Brazilian E-Commerce (Olist)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- Download and extract all CSVs to `retail_fulfillment/data/`

**NFL Analytics** — Data loads automatically via `nfl-data-py` (no download needed)

**Credit Risk** — [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
- Download `application_train.csv`, `bureau.csv`, `previous_application.csv` to `credit_risk/data/`

> **Note:** All apps run with realistic synthetic data if real datasets are not present. Synthetic mode is labeled in the UI.

### 4. Run an app
```bash
# Retail Fulfillment
cd retail_fulfillment
streamlit run app.py

# NFL Analytics
cd nfl_analytics
streamlit run app.py

# Credit Risk
cd credit_risk
streamlit run app.py
```

---

## Architecture

```
dataplus-analytics/
├── shared/               # Common utilities, theme, config
├── retail_fulfillment/   # Last-mile fulfillment analytics
│   ├── app.py
│   ├── pipelines/        # Data loading & feature engineering
│   ├── models/           # ML models (delay prediction, CSAT, SLA risk)
│   └── pages/            # 5 Streamlit dashboard pages
├── nfl_analytics/        # NFL performance analytics
│   ├── app.py
│   ├── pipelines/
│   ├── models/           # Win probability, player clustering, drive success
│   └── pages/
└── credit_risk/          # Credit risk & portfolio analytics
    ├── app.py
    ├── pipelines/
    ├── models/           # Default probability, scorecard, stress testing
    └── pages/
```

## Tech Stack

- **Dashboards:** Streamlit + Plotly
- **ML:** scikit-learn, XGBoost, LightGBM, Prophet, SHAP
- **Data:** pandas, NumPy, SQLAlchemy
- **NFL Data:** nfl-data-py (nflverse)
