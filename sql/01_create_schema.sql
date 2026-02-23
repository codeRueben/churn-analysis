-- SQLite schema for subscription churn analytics

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS customer_churn;

CREATE TABLE customer_churn (
    customer_id INTEGER PRIMARY KEY,
    gender TEXT,
    age INTEGER,
    region TEXT,
    subscription_type TEXT,
    tenure_months INTEGER,
    monthly_charges REAL,
    total_charges REAL,
    support_tickets INTEGER,
    last_login TEXT,
    churn TEXT,
    monthly_avg_revenue REAL,
    days_since_login INTEGER,
    engagement_score REAL,
    tenure_bin TEXT,
    clv_segment TEXT
);

CREATE INDEX IF NOT EXISTS idx_customer_churn_region ON customer_churn(region);
CREATE INDEX IF NOT EXISTS idx_customer_churn_subscription ON customer_churn(subscription_type);
CREATE INDEX IF NOT EXISTS idx_customer_churn_churn ON customer_churn(churn);
CREATE INDEX IF NOT EXISTS idx_customer_churn_tenure ON customer_churn(tenure_months);
