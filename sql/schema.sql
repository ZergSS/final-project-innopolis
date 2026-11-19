-- ============================================================================
-- Схема многослойного хранилища данных (PostgreSQL 16)
-- Блок 2.2: Организация логических слоев данных (Raw -> Cleaned -> Features -> Enriched)
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;

-- 1. RAW LAYER: исходные данные «как есть» из ai4i2020.csv без модификаций
DROP TABLE IF EXISTS raw.ai4i_raw CASCADE;
CREATE TABLE raw.ai4i_raw (
    udi                 INTEGER PRIMARY KEY,
    product_id          VARCHAR(32) NOT NULL,
    type                VARCHAR(8) NOT NULL,
    air_temperature_k   DOUBLE PRECISION,
    process_temperature_k DOUBLE PRECISION,
    rotational_speed_rpm INTEGER,
    torque_nm           DOUBLE PRECISION,
    tool_wear_min       INTEGER,
    machine_failure     INTEGER,
    twf                 INTEGER,
    hdf                 INTEGER,
    pwf                 INTEGER,
    osf                 INTEGER,
    rnf                 INTEGER,
    loaded_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. CLEANED LAYER: валидированные и очищенные данные (без пропусков, дубликатов, аномалий)
DROP TABLE IF EXISTS cleaned.ai4i_clean CASCADE;
CREATE TABLE cleaned.ai4i_clean (
    udi                 INTEGER PRIMARY KEY REFERENCES raw.ai4i_raw(udi) ON DELETE CASCADE,
    product_id          VARCHAR(32) NOT NULL UNIQUE,
    type                CHAR(1) NOT NULL CHECK (type IN ('L', 'M', 'H')),
    air_temperature_k   DOUBLE PRECISION NOT NULL CHECK (air_temperature_k BETWEEN 280.0 AND 330.0),
    process_temperature_k DOUBLE PRECISION NOT NULL CHECK (process_temperature_k BETWEEN 290.0 AND 340.0),
    rotational_speed_rpm INTEGER NOT NULL CHECK (rotational_speed_rpm BETWEEN 500 AND 4000),
    torque_nm           DOUBLE PRECISION NOT NULL CHECK (torque_nm BETWEEN 0.0 AND 120.0),
    tool_wear_min       INTEGER NOT NULL CHECK (tool_wear_min BETWEEN 0 AND 350),
    machine_failure     SMALLINT NOT NULL CHECK (machine_failure IN (0, 1)),
    twf                 SMALLINT NOT NULL CHECK (twf IN (0, 1)),
    hdf                 SMALLINT NOT NULL CHECK (hdf IN (0, 1)),
    pwf                 SMALLINT NOT NULL CHECK (pwf IN (0, 1)),
    osf                 SMALLINT NOT NULL CHECK (osf IN (0, 1)),
    rnf                 SMALLINT NOT NULL CHECK (rnf IN (0, 1)),
    cleaned_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai4i_clean_type ON cleaned.ai4i_clean(type);
CREATE INDEX IF NOT EXISTS idx_ai4i_clean_failure ON cleaned.ai4i_clean(machine_failure);

-- 3. FEATURES LAYER: подготовленные признаки для ML (5+ базовых признаков, анти-leakage ADR-1)
DROP TABLE IF EXISTS features.ai4i_features CASCADE;
CREATE TABLE features.ai4i_features (
    udi                 INTEGER PRIMARY KEY REFERENCES cleaned.ai4i_clean(udi) ON DELETE CASCADE,
    product_id          VARCHAR(32) NOT NULL UNIQUE,
    type_encoded        SMALLINT NOT NULL CHECK (type_encoded IN (0, 1, 2)), -- L=0, M=1, H=2
    air_temperature_k   DOUBLE PRECISION NOT NULL,
    process_temperature_k DOUBLE PRECISION NOT NULL,
    rotational_speed_rpm DOUBLE PRECISION NOT NULL,
    torque_nm           DOUBLE PRECISION NOT NULL,
    tool_wear_min       DOUBLE PRECISION NOT NULL,
    machine_failure     SMALLINT NOT NULL CHECK (machine_failure IN (0, 1)),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. ENRICHED LAYER (доп.): физически осмысленные вычисляемые признаки (для проверки H5)
DROP TABLE IF EXISTS enriched.ai4i_enriched CASCADE;
CREATE TABLE enriched.ai4i_enriched (
    udi                 INTEGER PRIMARY KEY REFERENCES features.ai4i_features(udi) ON DELETE CASCADE,
    product_id          VARCHAR(32) NOT NULL UNIQUE,
    type_encoded        SMALLINT NOT NULL,
    air_temperature_k   DOUBLE PRECISION NOT NULL,
    process_temperature_k DOUBLE PRECISION NOT NULL,
    rotational_speed_rpm DOUBLE PRECISION NOT NULL,
    torque_nm           DOUBLE PRECISION NOT NULL,
    tool_wear_min       DOUBLE PRECISION NOT NULL,
    -- Производные физические признаки:
    temp_delta_k        DOUBLE PRECISION NOT NULL, -- Process temp - Air temp
    mechanical_power_w  DOUBLE PRECISION NOT NULL, -- Torque * (Rotational_speed * 2 * pi / 60)
    torque_wear_product DOUBLE PRECISION NOT NULL, -- Torque * Tool_wear (нагрузка износа)
    wear_rate_norm      DOUBLE PRECISION NOT NULL, -- Нормированный износ по классу детали
    machine_failure     SMALLINT NOT NULL CHECK (machine_failure IN (0, 1)),
    enriched_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
