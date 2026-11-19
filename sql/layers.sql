-- ============================================================================
-- SQL-трансформации между слоями данных (PostgreSQL 16)
-- Идемпотентное заполнение: raw -> cleaned -> features -> enriched
-- ============================================================================

-- 1. Перенос и очистка: raw.ai4i_raw -> cleaned.ai4i_clean
INSERT INTO cleaned.ai4i_clean (
    udi, product_id, type,
    air_temperature_k, process_temperature_k,
    rotational_speed_rpm, torque_nm, tool_wear_min,
    machine_failure, twf, hdf, pwf, osf, rnf
)
SELECT DISTINCT ON (udi)
    udi,
    TRIM(product_id) AS product_id,
    UPPER(TRIM(type))::CHAR(1) AS type,
    air_temperature_k,
    process_temperature_k,
    rotational_speed_rpm,
    torque_nm,
    tool_wear_min,
    machine_failure::SMALLINT,
    COALESCE(twf, 0)::SMALLINT,
    COALESCE(hdf, 0)::SMALLINT,
    COALESCE(pwf, 0)::SMALLINT,
    COALESCE(osf, 0)::SMALLINT,
    COALESCE(rnf, 0)::SMALLINT
FROM raw.ai4i_raw
WHERE udi IS NOT NULL
  AND product_id IS NOT NULL
  AND UPPER(TRIM(type)) IN ('L', 'M', 'H')
  AND air_temperature_k BETWEEN 280.0 AND 330.0
  AND process_temperature_k BETWEEN 290.0 AND 340.0
  AND rotational_speed_rpm BETWEEN 500 AND 4000
  AND torque_nm BETWEEN 0.0 AND 120.0
  AND tool_wear_min BETWEEN 0 AND 350
  AND machine_failure IN (0, 1)
ORDER BY udi, loaded_at DESC
ON CONFLICT (udi) DO UPDATE SET
    product_id = EXCLUDED.product_id,
    type = EXCLUDED.type,
    air_temperature_k = EXCLUDED.air_temperature_k,
    process_temperature_k = EXCLUDED.process_temperature_k,
    rotational_speed_rpm = EXCLUDED.rotational_speed_rpm,
    torque_nm = EXCLUDED.torque_nm,
    tool_wear_min = EXCLUDED.tool_wear_min,
    machine_failure = EXCLUDED.machine_failure,
    twf = EXCLUDED.twf,
    hdf = EXCLUDED.hdf,
    pwf = EXCLUDED.pwf,
    osf = EXCLUDED.osf,
    rnf = EXCLUDED.rnf,
    cleaned_at = NOW();

-- 2. Формирование признаков для базовой модели (ADR-1, ADR-2): cleaned -> features
INSERT INTO features.ai4i_features (
    udi, product_id, type_encoded,
    air_temperature_k, process_temperature_k,
    rotational_speed_rpm, torque_nm, tool_wear_min,
    machine_failure
)
SELECT
    udi,
    product_id,
    CASE type
        WHEN 'L' THEN 0
        WHEN 'M' THEN 1
        WHEN 'H' THEN 2
    END::SMALLINT AS type_encoded,
    air_temperature_k,
    process_temperature_k,
    rotational_speed_rpm::DOUBLE PRECISION,
    torque_nm,
    tool_wear_min::DOUBLE PRECISION,
    machine_failure
FROM cleaned.ai4i_clean
ON CONFLICT (udi) DO UPDATE SET
    type_encoded = EXCLUDED.type_encoded,
    air_temperature_k = EXCLUDED.air_temperature_k,
    process_temperature_k = EXCLUDED.process_temperature_k,
    rotational_speed_rpm = EXCLUDED.rotational_speed_rpm,
    torque_nm = EXCLUDED.torque_nm,
    tool_wear_min = EXCLUDED.tool_wear_min,
    machine_failure = EXCLUDED.machine_failure,
    created_at = NOW();

-- 3. Обогащение физическими признаками (для экспериментов H5): features -> enriched
INSERT INTO enriched.ai4i_enriched (
    udi, product_id, type_encoded,
    air_temperature_k, process_temperature_k,
    rotational_speed_rpm, torque_nm, tool_wear_min,
    temp_delta_k, mechanical_power_w, torque_wear_product, wear_rate_norm,
    machine_failure
)
SELECT
    udi,
    product_id,
    type_encoded,
    air_temperature_k,
    process_temperature_k,
    rotational_speed_rpm,
    torque_nm,
    tool_wear_min,
    ROUND((process_temperature_k - air_temperature_k)::NUMERIC, 4)::DOUBLE PRECISION AS temp_delta_k,
    ROUND((torque_nm * rotational_speed_rpm * 2.0 * PI() / 60.0)::NUMERIC, 4)::DOUBLE PRECISION AS mechanical_power_w,
    ROUND((torque_nm * tool_wear_min)::NUMERIC, 4)::DOUBLE PRECISION AS torque_wear_product,
    ROUND((tool_wear_min / CASE type_encoded WHEN 0 THEN 200.0 WHEN 1 THEN 220.0 ELSE 240.0 END)::NUMERIC, 4)::DOUBLE PRECISION AS wear_rate_norm,
    machine_failure
FROM features.ai4i_features
ON CONFLICT (udi) DO UPDATE SET
    temp_delta_k = EXCLUDED.temp_delta_k,
    mechanical_power_w = EXCLUDED.mechanical_power_w,
    torque_wear_product = EXCLUDED.torque_wear_product,
    wear_rate_norm = EXCLUDED.wear_rate_norm,
    machine_failure = EXCLUDED.machine_failure,
    enriched_at = NOW();
