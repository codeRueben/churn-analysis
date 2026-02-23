# Subscription Churn Analytics (End-to-End Portfolio Project)

A production-style analytics project for a subscription-based service. This repository covers the full workflow from synthetic data generation to data engineering, SQL analytics, predictive modeling, and a live interactive dashboard.

## Project Goals
- Analyze customer churn patterns and quantify revenue impact.
- Identify high-risk cohorts and high-value churn segments.
- Train and evaluate machine learning models for churn prediction.
- Deliver an interactive dashboard for KPI monitoring and what-if scoring.

## Repository Structure
```text
.
├── README.md
├── requirements.txt
├── data
│   ├── raw
│   │   └── customers_raw.csv
│   ├── processed
│   │   └── customers_processed.csv
│   ├── models
│   │   ├── best_model.joblib
│   │   └── model_metadata.json
│   └── subscription_analytics.sqlite
├── notebooks
│   ├── 01_data_generation.ipynb
│   ├── 02_data_cleaning_feature_engineering.ipynb
│   ├── 03_eda.ipynb
│   └── 04_modeling.ipynb
├── src
│   ├── __init__.py
│   ├── config.py
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── make_visuals.py
│   └── db_loader.py
├── sql
│   ├── 01_create_schema.sql
│   ├── 02_load_data.sql
│   └── 03_business_queries.sql
├── scripts
│   └── run_pipeline.py
└── dashboard
    ├── app.py
    ├── assets
    │   └── styles.css
    └── images
        ├── churn_distribution.png
        ├── churn_by_subscription.png
        ├── churn_by_region.png
        ├── tenure_vs_churn.png
        ├── correlation_heatmap.png
        ├── cohort_tenure_churn.png
        └── customer_segmentation.png
```

## Dataset Description
Synthetic dataset size: **15,000 customers**

### Raw Columns
- `customer_id`
- `gender`
- `age`
- `region`
- `subscription_type`
- `tenure_months`
- `monthly_charges`
- `total_charges`
- `support_tickets`
- `last_login`
- `churn` (`Yes`/`No`)

### Engineered Features
- `monthly_avg_revenue`
- `days_since_login`
- `engagement_score`
- `tenure_bin`
- `clv_segment`

## Tech Stack
- Python 3.10+
- pandas, numpy
- scikit-learn (Logistic Regression, Random Forest)
- XGBoost (optional if installed)
- plotly, dash
- matplotlib, seaborn
- sqlite3

## Quick Start (Mac Compatible)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run End-to-End Pipeline
```bash
python3 scripts/run_pipeline.py
```
Pipeline outputs:
- `data/raw/customers_raw.csv`
- `data/processed/customers_processed.csv`
- `data/models/best_model.joblib`
- `data/models/model_metadata.json`
- `data/subscription_analytics.sqlite`
- all key charts in `dashboard/images/`

## Run SQL Analysis
```bash
sqlite3 data/subscription_analytics.sqlite < sql/03_business_queries.sql
```

## Launch Dashboard
```bash
python3 dashboard/app.py
```
Then open [http://127.0.0.1:8050](http://127.0.0.1:8050).

Dashboard includes:
- KPI cards: churn rate, average monthly revenue, monthly revenue at risk
- Interactive visuals: churn by subscription, churn by region, tenure vs churn
- 3D Insights Lab: rotatable customer atlas and churn risk surface
- Churn prediction simulator with probability output and recommendation

## Notebook Workflow
1. `notebooks/01_data_generation.ipynb` - synthetic dataset generation
2. `notebooks/02_data_cleaning_feature_engineering.ipynb` - cleaning + feature engineering
3. `notebooks/03_eda.ipynb` - distributions, correlation, cohorts, segmentation
4. `notebooks/04_modeling.ipynb` - model training + evaluation

## Model Results (Latest Run)
- Best model: **Random Forest**
- Logistic Regression:
  - Accuracy: `0.9467`
  - Precision: `0.9062`
  - Recall: `0.8996`
  - ROC AUC: `0.9678`
- Random Forest:
  - Accuracy: `0.9563`
  - Precision: `0.9555`
  - Recall: `0.8827`
  - ROC AUC: `0.9694`

## Business Insights (Latest Run)
- Overall churn rate: **27.57%**
- Monthly revenue at risk from churners: **$193,011**
- Estimated annualized revenue loss: **$2,316,132**
- Highest-risk subscription tier: **Basic (38.49% churn)**
- Highest-risk region: **South (29.28% churn)**
- Ticket escalation signal:
  - `0-1` tickets: 20.49% churn
  - `7+` tickets: 53.41% churn

## Reproducibility Notes
- Data generation uses a fixed random seed for repeatable outputs.
- The code gracefully skips XGBoost if it is not installed in the environment.
- All visuals are auto-exported to `dashboard/images` for reporting and portfolio presentation.
