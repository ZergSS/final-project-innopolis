-- ============================================================================
-- SQL-функции и аналитические витрины для Offline Feature Store (PostgreSQL 16)
-- ============================================================================

-- 1. Функция получения агрегированного профиля станка по историческим замерам
CREATE OR REPLACE FUNCTION features.fn_get_equipment_history_stats(
    p_machine_type CHAR(1) DEFAULT NULL
)
RETURNS TABLE (
    machine_type            CHAR(1),
    samples_count           BIGINT,
    avg_air_temp_k          NUMERIC(8, 2),
    avg_process_temp_k      NUMERIC(8, 2),
    avg_temp_delta_k        NUMERIC(8, 2),
    avg_rpm                 NUMERIC(10, 2),
    avg_torque_nm           NUMERIC(8, 2),
    avg_mechanical_power_w  NUMERIC(10, 2),
    max_tool_wear_min       INTEGER,
    failure_rate_pct        NUMERIC(6, 2)
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        c.machine_type,
        COUNT(*) AS samples_count,
        ROUND(AVG(e.air_temperature_k)::NUMERIC, 2) AS avg_air_temp_k,
        ROUND(AVG(e.process_temperature_k)::NUMERIC, 2) AS avg_process_temp_k,
        ROUND(AVG(e.temp_delta_k)::NUMERIC, 2) AS avg_temp_delta_k,
        ROUND(AVG(e.rotational_speed_rpm)::NUMERIC, 2) AS avg_rpm,
        ROUND(AVG(e.torque_nm)::NUMERIC, 2) AS avg_torque_nm,
        ROUND(AVG(e.mechanical_power_w)::NUMERIC, 2) AS avg_mechanical_power_w,
        MAX(e.tool_wear_min)::INTEGER AS max_tool_wear_min,
        ROUND(AVG(e.machine_failure)::NUMERIC * 100, 2) AS failure_rate_pct
    FROM enriched.ai4i_enriched e
    JOIN cleaned.ai4i_clean c ON c.udi = e.udi
    WHERE p_machine_type IS NULL OR c.machine_type = UPPER(TRIM(p_machine_type))
    GROUP BY c.machine_type
    ORDER BY c.machine_type;
$$;

-- 2. Функция ретроспективной материализации признаков по диапазону UDI
CREATE OR REPLACE FUNCTION features.fn_backfill_features_range(
    p_udi_from INTEGER,
    p_udi_to   INTEGER
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_affected INTEGER := 0;
BEGIN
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
    WHERE udi BETWEEN p_udi_from AND p_udi_to
    ON CONFLICT (udi) DO UPDATE SET
        type_encoded = EXCLUDED.type_encoded,
        air_temperature_k = EXCLUDED.air_temperature_k,
        process_temperature_k = EXCLUDED.process_temperature_k,
        rotational_speed_rpm = EXCLUDED.rotational_speed_rpm,
        torque_nm = EXCLUDED.torque_nm,
        tool_wear_min = EXCLUDED.tool_wear_min,
        machine_failure = EXCLUDED.machine_failure,
        created_at = NOW();

    GET DIAGNOSTICS v_affected = ROW_COUNT;
    RETURN v_affected;
END;
$$;

-- 3. Представление для быстрой выгрузки онлайн-векторов в Redis Feature Store
CREATE OR REPLACE VIEW features.v_online_feature_vectors AS
SELECT
    e.product_id,
    e.udi,
    e.type_encoded,
    e.air_temperature_k,
    e.process_temperature_k,
    e.rotational_speed_rpm,
    e.torque_nm,
    e.tool_wear_min,
    e.temp_delta_k,
    e.mechanical_power_w,
    e.torque_wear_product,
    e.wear_rate_norm
FROM enriched.ai4i_enriched e
ORDER BY e.udi;