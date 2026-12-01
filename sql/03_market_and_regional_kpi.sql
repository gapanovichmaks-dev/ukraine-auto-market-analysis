USE ukraine_auto_market;

-- ЗАПИТ 1: Структура ринку за сегментами (Нові, Імпорт б/в, Вторичка) по роках
WITH segment_yearly AS (
    SELECT 
        f.reg_year,
        op.market_segment,
        COUNT(*) AS deals
    FROM fact_registrations f
    INNER JOIN dim_operations op ON f.oper_code = op.oper_code
    GROUP BY f.reg_year, op.market_segment
)
SELECT 
    reg_year,
    market_segment,
    deals,
    ROUND(deals * 100.0 / SUM(deals) OVER(PARTITION BY reg_year), 1) AS share_pct
FROM segment_yearly
ORDER BY reg_year, deals DESC;

-- ЗАПИТ 2 (Гіпотеза H2): Регіональна концентрація (Парето) + зсув 2021 vs 2025
WITH regional_stats AS (
    SELECT 
        r.region_name,
        r.macro_region,
        COUNT(*) AS total_deals_5y,
        SUM(CASE WHEN f.reg_year = 2021 THEN 1 ELSE 0 END) AS deals_2021,
        SUM(CASE WHEN f.reg_year = 2025 THEN 1 ELSE 0 END) AS deals_2025
    FROM fact_registrations f
    INNER JOIN dim_regions r ON f.region_code = r.region_code
    WHERE f.region_code <> '00'
    GROUP BY r.region_name, r.macro_region
)
SELECT 
    DENSE_RANK() OVER(ORDER BY total_deals_5y DESC) AS region_rank,
    region_name,
    macro_region,
    total_deals_5y,
    ROUND(
        SUM(total_deals_5y) OVER(ORDER BY total_deals_5y DESC) * 100.0 
        / SUM(total_deals_5y) OVER(), 
    1) AS cumulative_share_pct,
    deals_2021,
    deals_2025,
    ROUND((deals_2025 - deals_2021) * 100.0 / NULLIF(deals_2021, 0), 1) AS change_25_vs_21_pct
FROM regional_stats
ORDER BY total_deals_5y DESC;

-- ЗАПИТ 3 (Гіпотеза H1): Вікова структура угод (цільові сегменти для СТО)
WITH age_segments AS (
    SELECT 
        CASE 
            WHEN car_age_at_deal <= 3 THEN '1. 0-3 роки (Гарантійні)'
            WHEN car_age_at_deal BETWEEN 4 AND 7 THEN '2. 4-7 років (Постгарантійні)'
            WHEN car_age_at_deal BETWEEN 8 AND 15 THEN '3. 8-15 років (Ядро попиту СТО)'
            ELSE '4. 16+ років (Старий сегмент)'
        END AS age_group,
        COUNT(*) AS deals
    FROM fact_registrations
    GROUP BY age_group
)
SELECT 
    age_group,
    deals,
    ROUND(deals * 100.0 / SUM(deals) OVER(), 1) AS share_pct
FROM age_segments
ORDER BY age_group;

-- ЗАПИТ 4 (Гіпотеза H3 / Асортимент): Топ-3 марки авто та середній вік у кожному макрорегіоні
WITH macro_brands AS (
    SELECT 
        r.macro_region,
        f.brand,
        COUNT(*) AS deals,
        ROUND(AVG(f.car_age_at_deal), 1) AS avg_age_at_deal
    FROM fact_registrations f
    INNER JOIN dim_regions r ON f.region_code = r.region_code
    WHERE f.region_code <> '00'
    GROUP BY r.macro_region, f.brand
),
ranked_brands AS (
    SELECT 
        macro_region,
        brand,
        deals,
        avg_age_at_deal,
        DENSE_RANK() OVER(PARTITION BY macro_region ORDER BY deals DESC) AS brand_rank
    FROM macro_brands
)
SELECT 
    macro_region,
    brand_rank,
    brand,
    deals,
    avg_age_at_deal
FROM ranked_brands
WHERE brand_rank <= 3
ORDER BY macro_region, brand_rank;