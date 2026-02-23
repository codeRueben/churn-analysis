-- Run from project root with:
-- sqlite3 data/subscription_analytics.sqlite < sql/02_load_data.sql

.read sql/01_create_schema.sql

.mode csv
.headers on
.import --skip 1 data/processed/customers_processed.csv customer_churn

-- Validate load
SELECT COUNT(*) AS total_rows_loaded FROM customer_churn;
