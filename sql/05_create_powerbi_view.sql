USE ukraine_auto_market;

-- 1. Транзакційна вітрина для Power BI
CREATE OR REPLACE VIEW vw_powerbi_fact AS
SELECT 
    reg_date,
    region_code,
    oper_code,
    fuel_id,
    person_type,
    brand,
    car_age_at_deal,
    COUNT(*) AS deals_count
FROM fact_registrations
GROUP BY 
    reg_date,
    region_code,
    oper_code,
    fuel_id,
    person_type,
    brand,
    car_age_at_deal;

-- 2. Вітрина унікального парку в обігу (остання реєстрація на кожен непорожній VIN)
CREATE OR REPLACE VIEW vw_unique_fleet_vin AS
WITH ranked_vin AS (
    SELECT 
        vin_clean,
        reg_date,
        reg_year,
        region_code,
        oper_code,
        fuel_id,
        person_type,
        brand,
        model,
        make_year,
        GREATEST(0, 2025 - make_year) AS car_age_2025,
        ROW_NUMBER() OVER(PARTITION BY vin_clean ORDER BY reg_date DESC, reg_id DESC) AS rn
    FROM fact_registrations
    WHERE vin_clean IS NOT NULL
)
SELECT 
    vin_clean,
    reg_date AS last_reg_date,
    reg_year AS last_reg_year,
    region_code,
    oper_code,
    fuel_id,
    person_type,
    brand,
    model,
    make_year,
    car_age_2025
FROM ranked_vin
WHERE rn = 1;