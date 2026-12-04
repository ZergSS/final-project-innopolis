"""Интеграционные тесты REST API, Pydantic-схем, CRUD и KafkaEventBus."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.kafka_bus import KafkaEventBus
from app.schemas import SensorFeaturesInput, TelemetryCreate


def test_sensor_schema_validation_bounds_and_thermodynamics() -> None:
    """Проверяет нормализацию Type и отсечение нефизичных показаний датчиков."""
    valid = SensorFeaturesInput(
        machine_type="m",  # type: ignore[arg-type]
        air_temperature_k=298.5,
        process_temperature_k=308.9,
        rotational_speed_rpm=1500,
        torque_nm=41.2,
        tool_wear_min=95,
    )
    assert valid.machine_type == "M"

    # Нарушение термодинамики: process_temperature < air_temperature
    with pytest.raises(ValidationError):
        SensorFeaturesInput(
            machine_type="L",
            air_temperature_k=310.0,
            process_temperature_k=305.0,
            rotational_speed_rpm=1500,
            torque_nm=40.0,
            tool_wear_min=50,
        )

    # Выход крутящего момента за физический предел [0, 120]
    with pytest.raises(ValidationError):
        SensorFeaturesInput(
            machine_type="H",
            air_temperature_k=300.0,
            process_temperature_k=310.0,
            rotational_speed_rpm=1500,
            torque_nm=180.0,
            tool_wear_min=50,
        )


@pytest.mark.asyncio
async def test_health_and_model_info_endpoints(api_client: AsyncClient) -> None:
    """Проверяет системные пробы /healthz, /readyz и метаданные модели."""
    health_res = await api_client.get("/healthz")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "ok"}

    ready_res = await api_client.get("/readyz")
    assert ready_res.status_code == 200
    assert ready_res.json()["dependencies"]["ml_model"] is True

    info_res = await api_client.get("/api/v1/model/info")
    assert info_res.status_code == 200
    body = info_res.json()
    assert body["model_version"] == "v1"
    assert body["threshold"] == pytest.approx(0.70)


@pytest.mark.asyncio
async def test_predict_and_telemetry_idempotency(api_client: AsyncClient) -> None:
    """Проверяет /predict, сохранение телеметрии и идемпотентность /telemetry/bulk."""
    payload = {
        "equipment_id": "CNC-101",
        "timestamp": "2026-12-04T12:00:00Z",
        "machine_type": "L",
        "air_temperature_k": 299.1,
        "process_temperature_k": 309.4,
        "rotational_speed_rpm": 1480,
        "torque_nm": 46.5,
        "tool_wear_min": 140,
    }

    pred_res = await api_client.post("/api/v1/predict", json=payload)
    assert pred_res.status_code == 200
    pred_data = pred_res.json()
    assert 0.0 <= pred_data["failure_probability"] <= 1.0
    assert pred_data["predicted_failure"] in (0, 1)

    ingest_res = await api_client.post("/api/v1/telemetry", json=payload)
    assert ingest_res.status_code == 201
    assert ingest_res.json()["equipment_id"] == "CNC-101"

    # Повторный bulk с тем же (equipment_id, timestamp) не создаёт дублей
    bulk_res = await api_client.post("/api/v1/telemetry/bulk", json={"items": [payload]})
    assert bulk_res.status_code == 200
    assert bulk_res.json()["received"] == 1
    assert bulk_res.json()["inserted"] == 0

    history_res = await api_client.get("/api/v1/predictions", params={"equipment_id": "CNC-101"})
    assert history_res.status_code == 200
    assert len(history_res.json()) >= 1

    summary_res = await api_client.get("/api/v1/fleet/summary")
    assert summary_res.status_code == 200
    assert summary_res.json()["total_equipment"] >= 1


@pytest.mark.asyncio
async def test_kafka_bus_process_message_and_alert_publishing(
    async_db_session: AsyncSession,
) -> None:
    """Проверяет обработку сообщения из Kafka и отправку критического алерта при высоком риске."""

    class _DummySessionCtx:
        async def __aenter__(self) -> AsyncSession:
            return async_db_session

        async def __aexit__(self, *args: Any) -> None:
            return None

    def _mock_inference(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "failure_probability": 0.91,
            "predicted_failure": 1,
            "risk_level": "CRITICAL",
            "threshold": 0.70,
            "model_version": "v1",
        }

    bus = KafkaEventBus(
        session_factory=lambda: _DummySessionCtx(),  # type: ignore[arg-type, return-value]
        inference_fn=_mock_inference,
    )
    mock_producer = AsyncMock()
    bus._producer = mock_producer

    msg = TelemetryCreate(
        equipment_id="CNC-999",
        timestamp=datetime(2026, 12, 4, 15, 30, tzinfo=timezone.utc),
        machine_type="H",
        air_temperature_k=301.0,
        process_temperature_k=310.0,
        rotational_speed_rpm=1320,
        torque_nm=62.0,
        tool_wear_min=220,
    ).model_dump()

    result = await bus.process_single_message(msg)
    assert result["predicted_failure"] == 1
    mock_producer.send_and_wait.assert_awaited_once()