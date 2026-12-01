USE ukraine_auto_market;

-- ЗАПИТ 1 (Гіпотеза H4): Динаміка палива та темпи зростання EV / Hybrid (YoY)
WITH fuel_yearly AS (
    SELECT 
        f.reg_year,
        fl.fuel_group,
        COUNT(*) AS deals
    FROM fact_registrations f
    INNER JOIN dim_fuel fl ON f.fuel_id = fl.fuel_id
    WHERE f.fuel_id <> 6
    GROUP BY f.reg_year, fl.fuel_group
),
fuel_with_lag AS (
    SELECT 
        reg_year,
        fuel_group,
        deals,
        ROUND(deals * 100.0 / SUM(deals) OVER(PARTITION BY reg_year), 2) AS market_share_pct,
        LAG(deals) OVER(PARTITION BY fuel_group ORDER BY reg_year) AS prev_year_deals
    FROM fuel_yearly
)
SELECT 
    reg_year,
    fuel_group,
    deals,
    market_share_pct,
    ROUND((deals - prev_year_deals) * 100.0 / NULLIF(prev_year_deals, 0), 1) AS yoy_growth_pct
FROM fuel_with_lag
WHERE fuel_group IN ('Електро (EV)', 'Гібрид (HEV/PHEV)', 'Бензин', 'Дизель')
ORDER BY fuel_group, reg_year;

-- ЗАПИТ 2А (Гіпотеза H4): Топ-7 регіонів за кількістю угод з електромобілями (2024-2025)
SELECT 
    r.region_name,
    COUNT(*) AS ev_deals_24_25,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 1) AS share_of_ev_market_pct,
    ROUND(AVG(f.car_age_at_deal), 1) AS avg_ev_age_at_deal
FROM fact_registrations f
INNER JOIN dim_regions r ON f.region_code = r.region_code
WHERE f.fuel_id = 4 
  AND f.reg_year IN (2024, 2025)
  AND f.region_code <> '00'
GROUP BY r.region_name
ORDER BY ev_deals_24_25 DESC
LIMIT 7;

-- ЗАПИТ 2Б: Топ-7 брендів електромобілів в Україні (2024-2025)
SELECT 
    brand,
    COUNT(*) AS ev_deals_24_25,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 1) AS brand_ev_share_pct,
    ROUND(AVG(car_age_at_deal), 1) AS avg_ev_age_at_deal
FROM fact_registrations
WHERE fuel_id = 4 
  AND reg_year IN (2024, 2025)
GROUP BY brand
ORDER BY ev_deals_24_25 DESC
LIMIT 7;

-- ЗАПИТ 3: Сезонність реєстрацій по місяцях (середня кількість угод та розкид min/max)
WITH monthly_totals AS (
    SELECT 
        reg_year,
        reg_month,
        COUNT(*) AS deals
    FROM fact_registrations
    GROUP BY reg_year, reg_month
)
SELECT 
    reg_month,
    ROUND(AVG(deals), 0) AS avg_monthly_deals,
    MIN(deals) AS min_deals,
    MAX(deals) AS max_deals,
    ROUND(AVG(deals) * 100.0 / AVG(AVG(deals)) OVER(), 1) AS seasonality_index_pct
FROM monthly_totals
GROUP BY reg_month
ORDER BY reg_month;