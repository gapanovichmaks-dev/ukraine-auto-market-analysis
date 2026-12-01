USE ukraine_auto_market;

-- 1. Загальна воронка та контроль рядків по роках (ціль: 6 647 454)
SELECT 
    reg_year,
    COUNT(*) AS clean_rows,
    COUNT(vin_clean) AS rows_with_vin,
    COUNT(DISTINCT vin_clean) AS unique_vins,
    ROUND(SUM(CASE WHEN region_code = '00' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS unknown_region_pct
FROM fact_registrations
GROUP BY reg_year WITH ROLLUP;

-- 2. Перевірка на NULL по обов'язкових ключах та аномалії віку/дат
SELECT 
    SUM(CASE WHEN reg_date IS NULL THEN 1 ELSE 0 END) AS null_dates,
    SUM(CASE WHEN region_code IS NULL THEN 1 ELSE 0 END) AS null_regions,
    SUM(CASE WHEN oper_code IS NULL THEN 1 ELSE 0 END) AS null_opers,
    SUM(CASE WHEN car_age_at_deal < 0 OR car_age_at_deal > 75 THEN 1 ELSE 0 END) AS invalid_age_rows,
    SUM(CASE WHEN reg_year NOT BETWEEN 2021 AND 2025 THEN 1 ELSE 0 END) AS out_of_range_years
FROM fact_registrations;

-- 3. Аудит сирих значень пального та частка fuel_id = 6 по роках (фікс B3, B4)
SELECT 
    UPPER(TRIM(fuel)) AS raw_fuel_value,
    COUNT(*) AS raw_count
FROM raw_registrations
WHERE kind = 'ЛЕГКОВИЙ'
GROUP BY UPPER(TRIM(fuel))
ORDER BY raw_count DESC;

SELECT 
    reg_year,
    SUM(CASE WHEN fuel_id = 6 THEN 1 ELSE 0 END) AS other_fuel_rows,
    ROUND(SUM(CASE WHEN fuel_id = 6 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS other_fuel_pct
FROM fact_registrations
GROUP BY reg_year
ORDER BY reg_year;

-- 4. Перевірка дублів транзакцій (однаковий VIN + дата + код операції) (фікс B5)
SELECT 
    COUNT(*) AS duplicate_vin_date_oper_groups
FROM (
    SELECT vin_clean, reg_date, oper_code, COUNT(*) AS cnt
    FROM fact_registrations
    WHERE vin_clean IS NOT NULL
    GROUP BY vin_clean, reg_date, oper_code
    HAVING cnt > 1
) dup;

-- 5. Аудит якості VIN (довжина 17 символів за ISO 3779 без заглушок) та підрахунок унікального парку
SELECT 
    COUNT(*) AS total_cleaned_deals,
    SUM(CASE WHEN vin_clean IS NULL THEN 1 ELSE 0 END) AS null_or_invalid_vin_deals,
    COUNT(vin_clean) AS valid_vin_deals,
    COUNT(DISTINCT vin_clean) AS unique_valid_vins
FROM fact_registrations;

-- 6. Еталонна вигрузка по 27 регіонах для автоматичної звірки SQL <-> Python (docs/sql_region_reference.csv)
SELECT 
    f.region_code,
    r.region_name,
    COUNT(*) AS total_deals,
    SUM(CASE WHEN f.car_age_at_deal BETWEEN 8 AND 15 THEN 1 ELSE 0 END) AS target_sto_deals,
    SUM(CASE WHEN f.fuel_id = 4 THEN 1 ELSE 0 END) AS ev_deals
FROM fact_registrations f
INNER JOIN dim_regions r ON f.region_code = r.region_code
WHERE f.region_code <> '00'
GROUP BY f.region_code, r.region_name
ORDER BY total_deals DESC;