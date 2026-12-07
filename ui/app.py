
"""Streamlit-интерфейс оператора: ввод телеметрии и прогноз отказа через REST API."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import httpx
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


def api_get(path: str) -> dict[str, Any] | None:
    try:
        response = httpx.get(f"{API_BASE_URL}{path}", timeout=10.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        st.error(f"API недоступен ({path}): {exc}")
        return None


def api_predict(payload: dict[str, Any]) -> dict[str, Any] | None:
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


def main() -> None:
    st.set_page_config(
        page_title="AI4I Predictive Maintenance",
        page_icon="🛠",
        layout="centered",
    )

    st.title("Предиктивное обслуживание оборудования")
    st.caption("AI4I 2020 — прогноз вероятности отказа по показаниям датчиков")

    model_info = api_get("/api/v1/model/info")

    if model_info:
        features = model_info.get("features") or []
        st.info(
            f"Модель {model_info.get('model_version')} · "
            f"архитектура {model_info.get('architecture')} · "
            f"порог {model_info.get('threshold')} · "
            f"входных признаков {len(features)}"
        )

        with col_left:
            machine_type = st.selectbox("Тип станка", ["L", "M", "H"], index=0)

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

    if submitted:
        payload = {
            "machine_type": machine_type,
            "air_temperature_k": air_temperature_k,
            "process_temperature_k": process_temperature_k,
            "rotational_speed_rpm": rotational_speed_rpm,
            "torque_nm": torque_nm,
            "tool_wear_min": tool_wear_min,
        }

        result = api_predict(payload)

        if result:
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

    history = st.session_state.get("history", [])

    if history:
        st.subheader("Последние прогнозы")
        st.dataframe(history, use_container_width=True)


if __name__ == "__main__":
    main()
