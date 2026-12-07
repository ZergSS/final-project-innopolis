
"""Streamlit-интерфейс оператора: прогноз отказа и мониторинг станков."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

RISK_COLORS = {
    "CRITICAL": "#c0392b",
    "WARNING": "#e67e22",
    "NORMAL": "#27ae60",
}

RISK_LABELS = {
    "CRITICAL": "КРИТИЧНО — остановить и осмотреть",
    "WARNING": "Повышенный риск — усиленный контроль",
    "NORMAL": "Норма",
}


def api_get(path: str) -> Any | None:
    """Получает данные из REST API."""
    try:
        response = httpx.get(
            f"{API_BASE_URL}{path}",
            timeout=10.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        st.error(f"API недоступен ({path}): {exc}")
        return None


def api_predict(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Отправляет телеметрию на расчёт прогноза."""
    try:
        response = httpx.post(
            f"{API_BASE_URL}/api/v1/predict",
            json=payload,
            timeout=15.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        st.error(f"Ошибка прогноза: {exc}")
        return None


def render_manual_prediction() -> None:
    """Форма ручного ввода телеметрии и отображение результата."""
    st.subheader("Ручной прогноз отказа")

    with st.form("telemetry_form"):
        col_left, col_right = st.columns(2)

        with col_left:
            machine_type = st.selectbox(
                "Тип станка",
                ["L", "M", "H"],
                index=0,
            )

            air_temperature_k = st.number_input(
                "Температура воздуха, K",
                min_value=295.3,
                max_value=304.5,
                value=299.0,
                step=0.1,
            )

            process_temperature_k = st.number_input(
                "Температура процесса, K",
                min_value=305.7,
                max_value=313.8,
                value=309.0,
                step=0.1,
            )

        with col_right:
            rotational_speed_rpm = st.number_input(
                "Обороты, rpm",
                min_value=1168,
                max_value=2886,
                value=1500,
                step=10,
            )

            torque_nm = st.number_input(
                "Крутящий момент, Н·м",
                min_value=3.8,
                max_value=76.6,
                value=45.0,
                step=0.5,
            )

            tool_wear_min = st.number_input(
                "Износ инструмента, мин",
                min_value=0,
                max_value=253,
                value=100,
                step=1,
            )

        submitted = st.form_submit_button(
            "Рассчитать риск отказа",
            use_container_width=True,
        )

    if not submitted:
        return

    payload = {
        "machine_type": machine_type,
        "air_temperature_k": air_temperature_k,
        "process_temperature_k": process_temperature_k,
        "rotational_speed_rpm": rotational_speed_rpm,
        "torque_nm": torque_nm,
        "tool_wear_min": tool_wear_min,
    }

    result = api_predict(payload)

    if not result:
        return

    probability = float(result["failure_probability"])
    risk = result["risk_level"]

    st.markdown(
        f"<h3 style='color:{RISK_COLORS.get(risk, '#333')}'>{RISK_LABELS.get(risk, risk)}</h3>",
        unsafe_allow_html=True,
    )

    st.metric(
        "Вероятность отказа",
        f"{probability:.1%}",
        f"порог {result['threshold']}",
    )

    st.progress(min(max(probability, 0.0), 1.0))

    st.caption(
        f"Решение: {'ОТКАЗ' if result['predicted_failure'] else 'без отказа'} · "
        f"задержка {result['latency_ms']:.2f} мс · "
        f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}"
    )

    history = st.session_state.setdefault("history", [])
    history.insert(0, {**payload, **result})
    del history[10:]

    st.subheader("Последние ручные прогнозы")
    st.dataframe(history, use_container_width=True)


def render_equipment_monitoring() -> None:
    """График истории вероятности отказа выбранного станка."""
    st.divider()
    st.header("Мониторинг оборудования")

    records = api_get("/api/v1/predictions?limit=500")

    if records is None:
        return

    if not isinstance(records, list) or not records:
        st.info(
            "В базе пока нет сохранённых прогнозов. "
            "Дождитесь поступления телеметрии от симулятора."
        )
        return

    equipment_ids = sorted(
        {
            record["equipment_id"]
            for record in records
            if record.get("equipment_id")
        }
    )

    if not equipment_ids:
        st.info("Не найдены идентификаторы оборудования.")
        return

    selected_equipment = st.selectbox(
        "Выберите станок",
        equipment_ids,
        key="selected_equipment",
    )

    encoded_id = quote(selected_equipment, safe="")
    equipment_records = api_get(
        f"/api/v1/predictions?equipment_id={encoded_id}&limit=500"
    )

    if equipment_records is None:
        return

    if not equipment_records:
        st.info("Для выбранного станка пока нет прогнозов.")
        return

    df = pd.DataFrame(equipment_records)

    required_columns = {
        "created_at",
        "failure_probability",
        "risk_level",
    }

    if not required_columns.issubset(df.columns):
        st.error("API вернул неполные данные для построения графика.")
        return

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        utc=True,
        errors="coerce",
    )

    df["failure_probability"] = pd.to_numeric(
        df["failure_probability"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["created_at", "failure_probability"]
    ).sort_values("created_at")

    if df.empty:
        st.info("Нет корректных данных для построения графика.")
        return

    st.subheader(f"История риска отказа: {selected_equipment}")

    total_predictions = len(df)
    latest = df.iloc[-1]
    latest_probability = float(latest["failure_probability"])
    latest_risk = str(latest["risk_level"])

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        "Последняя вероятность",
        f"{latest_probability:.1%}",
    )

    metric_col2.metric(
        "Текущий уровень риска",
        RISK_LABELS.get(latest_risk, latest_risk),
    )

    metric_col3.metric(
        "Количество прогнозов",
        total_predictions,
    )

    chart_df = pd.DataFrame(
        {
            "Время": df["created_at"],
            "Вероятность отказа, %": (
                df["failure_probability"] * 100
            ),
            "WARNING, %": 50.0,
            "CRITICAL, %": 70.0,
        }
    ).set_index("Время")

    st.line_chart(
        chart_df,
        y=[
            "Вероятность отказа, %",
            "WARNING, %",
            "CRITICAL, %",
        ],
        height=400,
        use_container_width=True,
    )

    st.caption(
        "Пороговые линии: 50% — WARNING, "
        "70% — CRITICAL. "
        "График показывает сохранённые прогнозы из PostgreSQL."
    )

    st.subheader("История прогнозов выбранного станка")

    display_columns = [
        column
        for column in [
            "id",
            "created_at",
            "failure_probability",
            "predicted_failure",
            "risk_level",
            "threshold",
            "model_version",
        ]
        if column in df.columns
    ]

    table_df = df.sort_values(
        "created_at",
        ascending=False,
    )[display_columns].head(20).copy()

    if "failure_probability" in table_df.columns:
        table_df["failure_probability"] = (
            table_df["failure_probability"].map(
                lambda value: f"{value:.1%}"
            )
        )

    table_df = table_df.rename(
        columns={
            "id": "ID",
            "created_at": "Время",
            "failure_probability": "Вероятность отказа",
            "predicted_failure": "Отказ",
            "risk_level": "Уровень риска",
            "threshold": "Порог",
            "model_version": "Версия модели",
        }
    )

    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AI4I Predictive Maintenance",
        page_icon="🛠",
        layout="wide",
    )

    st.title("Предиктивное обслуживание оборудования")
    st.caption(
        "AI4I 2020 — прогноз вероятности отказа "
        "по показаниям датчиков"
    )

    model_info = api_get("/api/v1/model/info")

    if model_info:
        features = model_info.get("features") or []

        st.info(
            f"Модель {model_info.get('model_version')} · "
            f"архитектура {model_info.get('architecture')} · "
            f"порог {model_info.get('threshold')} · "
            f"входных признаков {len(features)}"
        )

    render_manual_prediction()
    render_equipment_monitoring()


if __name__ == "__main__":
    main()
