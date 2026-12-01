-- ЕТАП 1: Створення бази даних та завантаження сирих даних (2021-2025)
-- Джерело: Єдиний державний портал відкритих даних (data.gov.ua)
-- Примітка: перед запуском увімкніть local_infile на сервері/клієнті MySQL та вкажіть свій шлях до raw_data/

CREATE DATABASE IF NOT EXISTS ukraine_auto_market
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

USE ukraine_auto_market;

DROP TABLE IF EXISTS raw_registrations;

CREATE TABLE raw_registrations (
    person VARCHAR(10),
    reg_addr_koatuu VARCHAR(50),
    oper_code VARCHAR(20),
    oper_name VARCHAR(255),
    d_reg VARCHAR(20),
    dep_code VARCHAR(20),
    dep VARCHAR(255),
    brand VARCHAR(100),
    model VARCHAR(150),
    vin VARCHAR(50),
    make_year VARCHAR(10),
    color VARCHAR(50),
    kind VARCHAR(100),
    body VARCHAR(100),
    purpose VARCHAR(100),
    fuel VARCHAR(100),
    capacity VARCHAR(20),
    own_weight VARCHAR(20),
    total_weight VARCHAR(20),
    n_reg_new VARCHAR(50)
);

-- Завантаження 5 річних файлів (використовуємо \r\n для коректного зчитування всіх рядків)
LOAD DATA LOCAL INFILE 'C:/ukraine-auto-market-analysis/raw_data/2021.csv'
INTO TABLE raw_registrations CHARACTER SET utf8mb4
FIELDS TERMINATED BY ';' ENCLOSED BY '"' LINES TERMINATED BY '\r\n' IGNORE 1 ROWS;

LOAD DATA LOCAL INFILE 'C:/ukraine-auto-market-analysis/raw_data/2022.csv'
INTO TABLE raw_registrations CHARACTER SET utf8mb4
FIELDS TERMINATED BY ';' ENCLOSED BY '"' LINES TERMINATED BY '\r\n' IGNORE 1 ROWS;

LOAD DATA LOCAL INFILE 'C:/ukraine-auto-market-analysis/raw_data/2023.csv'
INTO TABLE raw_registrations CHARACTER SET utf8mb4
FIELDS TERMINATED BY ';' ENCLOSED BY '"' LINES TERMINATED BY '\r\n' IGNORE 1 ROWS;

LOAD DATA LOCAL INFILE 'C:/ukraine-auto-market-analysis/raw_data/2024.csv'
INTO TABLE raw_registrations CHARACTER SET utf8mb4
FIELDS TERMINATED BY ';' ENCLOSED BY '"' LINES TERMINATED BY '\r\n' IGNORE 1 ROWS;

LOAD DATA LOCAL INFILE 'C:/ukraine-auto-market-analysis/raw_data/2025.csv'
INTO TABLE raw_registrations CHARACTER SET utf8mb4
FIELDS TERMINATED BY ';' ENCLOSED BY '"' LINES TERMINATED BY '\r\n' IGNORE 1 ROWS;