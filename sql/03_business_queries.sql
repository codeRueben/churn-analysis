-- 15 business queries for churn and revenue analytics

-- 1) Overall churn rate
SELECT
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS overall_churn_rate_pct
FROM customer_churn;

-- 2) Churn rate by region
SELECT
    region,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY region
ORDER BY churn_rate_pct DESC;

-- 3) Churn rate by subscription type
SELECT
    subscription_type,
    COUNT(*) AS customers,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY subscription_type
ORDER BY churn_rate_pct DESC;

-- 4) Churn by tenure cohort
SELECT
    tenure_bin,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY tenure_bin
ORDER BY MIN(tenure_months);

-- 5) Support ticket volume impact on churn
SELECT
    CASE
        WHEN support_tickets <= 1 THEN '0-1'
        WHEN support_tickets <= 3 THEN '2-3'
        WHEN support_tickets <= 6 THEN '4-6'
        ELSE '7+'
    END AS support_ticket_bucket,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY support_ticket_bucket
ORDER BY customers DESC;

-- 6) Average value and engagement by churn status
SELECT
    churn,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(AVG(total_charges), 2) AS avg_total_charges,
    ROUND(AVG(engagement_score), 2) AS avg_engagement_score,
    ROUND(AVG(days_since_login), 2) AS avg_days_since_login
FROM customer_churn
GROUP BY churn;

-- 7) Monthly revenue at risk by region (current churners)
SELECT
    region,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN monthly_charges ELSE 0 END), 2) AS monthly_revenue_at_risk
FROM customer_churn
GROUP BY region
ORDER BY monthly_revenue_at_risk DESC;

-- 8) Annualized revenue loss by subscription type
SELECT
    subscription_type,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN monthly_charges * 12 ELSE 0 END), 2) AS annual_revenue_lost
FROM customer_churn
GROUP BY subscription_type
ORDER BY annual_revenue_lost DESC;

-- 9) High-CLV churned customers (retention win-back list)
SELECT
    customer_id,
    region,
    subscription_type,
    total_charges,
    monthly_charges,
    engagement_score,
    support_tickets
FROM customer_churn
WHERE churn = 'Yes'
  AND clv_segment IN ('High CLV', 'Top CLV')
ORDER BY total_charges DESC
LIMIT 10;

-- 10) Churn rate by login recency bucket
SELECT
    CASE
        WHEN days_since_login <= 7 THEN '0-7 days'
        WHEN days_since_login <= 30 THEN '8-30 days'
        WHEN days_since_login <= 60 THEN '31-60 days'
        ELSE '60+ days'
    END AS login_recency_bucket,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY login_recency_bucket
ORDER BY customers DESC;

-- 11) Segment matrix: CLV by engagement band
SELECT
    clv_segment,
    CASE
        WHEN engagement_score >= 75 THEN 'High Engagement'
        WHEN engagement_score >= 45 THEN 'Medium Engagement'
        ELSE 'Low Engagement'
    END AS engagement_band,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY clv_segment, engagement_band
ORDER BY clv_segment, engagement_band;

-- 12) Regions with highest support burden and churn
SELECT
    region,
    ROUND(AVG(support_tickets), 2) AS avg_support_tickets,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churn = 'Yes' THEN monthly_charges ELSE 0 END), 2) AS monthly_revenue_at_risk
FROM customer_churn
GROUP BY region
HAVING AVG(support_tickets) > 1.5
ORDER BY churn_rate_pct DESC;

-- 13) Retention target pool: high spend, declining engagement, not churned yet
SELECT
    customer_id,
    region,
    subscription_type,
    monthly_charges,
    support_tickets,
    engagement_score,
    days_since_login
FROM customer_churn
WHERE churn = 'No'
  AND monthly_charges >= (SELECT AVG(monthly_charges) FROM customer_churn)
  AND engagement_score < 45
  AND days_since_login > 20
ORDER BY monthly_charges DESC
LIMIT 25;

-- 14) Churn rate by age group
SELECT
    CASE
        WHEN age < 25 THEN '18-24'
        WHEN age < 35 THEN '25-34'
        WHEN age < 45 THEN '35-44'
        WHEN age < 55 THEN '45-54'
        ELSE '55+'
    END AS age_group,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END), 2) AS churn_rate_pct
FROM customer_churn
GROUP BY age_group
ORDER BY age_group;

-- 15) Revenue uplift scenario: reduce churn by 5 percentage points per region
WITH region_metrics AS (
    SELECT
        region,
        COUNT(*) AS customers,
        AVG(monthly_charges) AS avg_monthly_charges,
        AVG(CASE WHEN churn = 'Yes' THEN 1.0 ELSE 0 END) AS current_churn_rate
    FROM customer_churn
    GROUP BY region
)
SELECT
    region,
    ROUND(current_churn_rate * 100, 2) AS current_churn_rate_pct,
    ROUND(MAX(current_churn_rate - 0.05, 0) * 100, 2) AS target_churn_rate_pct,
    ROUND((current_churn_rate - MAX(current_churn_rate - 0.05, 0)) * customers * avg_monthly_charges * 12, 2) AS projected_annual_revenue_saved
FROM region_metrics
ORDER BY projected_annual_revenue_saved DESC;
