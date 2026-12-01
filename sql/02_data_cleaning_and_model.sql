USE ukraine_auto_market;

SET SESSION sql_mode = 'STRICT_TRANS_TABLES,NO_ZERO_IN_DATE,NO_ZERO_DATE,ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION';

-- 1. ДОВІДНИК ОБЛАСТЕЙ УКРАЇНИ (dim_regions)
DROP TABLE IF EXISTS dim_regions;
CREATE TABLE dim_regions (
    region_code CHAR(2) PRIMARY KEY,
    region_name VARCHAR(50) NOT NULL,
    macro_region VARCHAR(30) NOT NULL
);

INSERT INTO dim_regions (region_code, region_name, macro_region) VALUES
('01', 'АР Крим', 'Південь'),
('05', 'Вінницька область', 'Центр'),
('07', 'Волинська область', 'Захід'),
('12', 'Дніпропетровська область', 'Схід'),
('14', 'Донецька область', 'Схід'),
('18', 'Житомирська область', 'Північ'),
('21', 'Закарпатська область', 'Захід'),
('23', 'Запорізька область', 'Південь'),
('26', 'Івано-Франківська область', 'Захід'),
('32', 'Київська область', 'Північ'),
('35', 'Кіровоградська область', 'Центр'),
('44', 'Луганська область', 'Схід'),
('46', 'Львівська область', 'Захід'),
('48', 'Миколаївська область', 'Південь'),
('51', 'Одеська область', 'Південь'),
('53', 'Полтавська область', 'Центр'),
('56', 'Рівненська область', 'Захід'),
('59', 'Сумська область', 'Північ'),
('61', 'Тернопільська область', 'Захід'),
('63', 'Харківська область', 'Схід'),
('65', 'Херсонська область', 'Південь'),
('68', 'Хмельницька область', 'Захід'),
('71', 'Черкаська область', 'Центр'),
('73', 'Чернівецька область', 'Захід'),
('74', 'Чернігівська область', 'Північ'),
('80', 'м. Київ', 'м. Київ'),
('85', 'м. Севастополь', 'Південь'),
('00', 'Невизначений регіон', 'Інше');

-- 2. ДОВІДНИК РИНКОВИХ ОПЕРАЦІЙ (dim_operations)
DROP TABLE IF EXISTS dim_operations;
CREATE TABLE dim_operations (
    oper_code VARCHAR(10) PRIMARY KEY,
    market_segment VARCHAR(40) NOT NULL,
    operation_group VARCHAR(60) NOT NULL,
    is_market_deal TINYINT(1) NOT NULL DEFAULT 1
);

INSERT INTO dim_operations (oper_code, market_segment, operation_group, is_market_deal) VALUES
('105', 'Нові авто', 'Первинна реєстрація (Нові)', 1),
('70',  'Імпорт б/в', 'Первинна реєстрація (Імпорт б/в)', 1),
('71',  'Імпорт б/в', 'Первинна реєстрація (Імпорт б/в)', 1),
('100', 'Імпорт б/в', 'Первинна реєстрація (Імпорт б/в)', 1),
('308', 'Вторинний ринок', 'Перереєстрація на нового власника (Договір)', 1),
('314', 'Вторинний ринок', 'Перереєстрація на нового власника (Договір)', 1),
('315', 'Вторинний ринок', 'Перереєстрація на нового власника (Торг. орг.)', 1),
('322', 'Вторинний ринок', 'Перереєстрація (Спадщина - неринкова)', 0);

-- 3. ДОВІДНИК ТИПІВ ПАЛЬНОГО (dim_fuel)
DROP TABLE IF EXISTS dim_fuel;
CREATE TABLE dim_fuel (
    fuel_id TINYINT PRIMARY KEY,
    fuel_group VARCHAR(30) NOT NULL
);

INSERT INTO dim_fuel (fuel_id, fuel_group) VALUES
(1, 'Бензин'),
(2, 'Дизель'),
(3, 'Газ / ГБО'),
(4, 'Електро (EV)'),
(5, 'Гібрид (HEV/PHEV)'),
(6, 'Інше / Невизначено');

-- 4. ОЧИЩЕНА ТАБЛИЦЯ ФАКТІВ (fact_registrations)
DROP TABLE IF EXISTS fact_registrations;
CREATE TABLE fact_registrations (
    reg_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    vin_clean VARCHAR(32) NULL,
    reg_date DATE NOT NULL,
    reg_year SMALLINT NOT NULL,
    reg_month TINYINT NOT NULL,
    region_code CHAR(2) NOT NULL,
    oper_code VARCHAR(10) NOT NULL,
    fuel_id TINYINT NOT NULL,
    person_type CHAR(1) NOT NULL,
    brand VARCHAR(60) NOT NULL,
    model VARCHAR(80) NOT NULL,
    make_year SMALLINT NOT NULL,
    car_age_at_deal SMALLINT NOT NULL,
    capacity INT NULL
);

INSERT INTO fact_registrations (
    vin_clean, reg_date, reg_year, reg_month, region_code, oper_code, 
    fuel_id, person_type, brand, model, make_year, car_age_at_deal, capacity
)
SELECT 
    CASE 
        WHEN CHAR_LENGTH(TRIM(r.vin)) = 17 
             AND UPPER(TRIM(r.vin)) REGEXP '^[A-HJ-NPR-Z0-9]{17}$'
             AND UPPER(TRIM(r.vin)) NOT REGEXP '^0+$'
        THEN UPPER(TRIM(r.vin))
        ELSE NULL
    END AS vin_clean,
    parsed.reg_date,
    YEAR(parsed.reg_date) AS reg_year,
    MONTH(parsed.reg_date) AS reg_month,
    COALESCE(reg.region_code, '00') AS region_code,
    TRIM(r.oper_code) AS oper_code,
    -- Явний мапінг пального (фікс B3, B4)
    CASE 
        WHEN UPPER(TRIM(r.fuel)) = 'БЕНЗИН' THEN 1
        WHEN UPPER(TRIM(r.fuel)) = 'ДИЗЕЛЬНЕ ПАЛИВО' THEN 2
        WHEN UPPER(TRIM(r.fuel)) IN (
            'БЕНЗИН АБО ГАЗ', 'ГАЗ', 'ДИЗЕЛЬНЕ ПАЛИВО АБО ГАЗ', 
            'ГАЗ МЕТАН', 'ГАЗ ПРОПАН-БУТАН'
        ) THEN 3
        WHEN UPPER(TRIM(r.fuel)) = 'ЕЛЕКТРО' THEN 4
        WHEN UPPER(TRIM(r.fuel)) IN (
            'БЕНЗИН АБО ЕЛЕКТРО', 'ДИЗЕЛЬНЕ ПАЛИВО АБО ЕЛЕКТРО', 
            'ЕЛЕКТРО АБО БЕНЗИН', 'ЕЛЕКТРО АБО ДИЗЕЛЬНЕ ПАЛИВО'
        ) THEN 5
        ELSE 6
    END AS fuel_id,
    CASE WHEN TRIM(r.person) IN ('P', 'J') THEN TRIM(r.person) ELSE 'P' END AS person_type,
    UPPER(TRIM(r.brand)) AS brand,
    UPPER(TRIM(r.model)) AS model,
    CAST(NULLIF(TRIM(r.make_year), '') AS UNSIGNED) AS make_year,
    GREATEST(0, YEAR(parsed.reg_date) - CAST(NULLIF(TRIM(r.make_year), '') AS UNSIGNED)) AS car_age_at_deal,
    NULLIF(CAST(NULLIF(TRIM(r.capacity), '') AS UNSIGNED), 0) AS capacity
FROM raw_registrations r
CROSS JOIN LATERAL (
    SELECT CASE 
        WHEN LENGTH(TRIM(r.d_reg)) = 10 THEN STR_TO_DATE(TRIM(r.d_reg), '%d.%m.%Y')
        WHEN LENGTH(TRIM(r.d_reg)) = 8  THEN STR_TO_DATE(TRIM(r.d_reg), '%d.%m.%y')
        ELSE NULL
    END AS reg_date
) parsed
INNER JOIN dim_operations op 
    ON TRIM(r.oper_code) = op.oper_code
LEFT JOIN dim_regions reg 
    ON LEFT(LPAD(TRIM(r.reg_addr_koatuu), 10, '0'), 2) = reg.region_code
WHERE r.kind = 'ЛЕГКОВИЙ'
  AND parsed.reg_date IS NOT NULL
  AND CAST(NULLIF(TRIM(r.make_year), '') AS UNSIGNED) BETWEEN 1950 AND 2026
  AND TRIM(r.brand) <> '';

-- 5. ІНДЕКСИ ТА ЇХ ПРИЗНАЧЕННЯ (фікс B12)
CREATE INDEX idx_reg_date ON fact_registrations(reg_date);                 -- фільтрація та агрегація за датами/місяцями
CREATE INDEX idx_year_region ON fact_registrations(reg_year, region_code); -- регіональні KPI та Парето в розрізі років
CREATE INDEX idx_vin_date ON fact_registrations(vin_clean, reg_date);      -- дедуплікація авто по VIN для оцінки парку
CREATE INDEX idx_person_fuel ON fact_registrations(person_type, fuel_id);  -- аналіз B2C/B2B та частки електромобілів