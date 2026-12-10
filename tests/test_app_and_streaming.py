
"""Интеграционные тесты REST API, Pydantic-схем, CRUD и KafkaEventBus."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from httpx import AsyncClient
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app import database as database_module
from app import main as app_module
from app.config import settings
from app.kafka_bus import KafkaEventBus
from app.schemas import SensorFeaturesInput, TelemetryCreate
from ml.inference import risk_level_for_probability
from ui.app import build_risk_chart


async def _run_asgi_lifespan(target: Any) -> list[dict[str, Any]]:
    """Проигрывает ASGI-lifespan (startup и shutdown) так же, как это делает uvicorn.

    ``httpx.ASGITransport`` события жизненного цикла не отправляет, поэтому без такого
    прогона поломка в ``lifespan`` приложения остаётся незамеченной тестами.
    """
    scope = {
        "type": "lifespan",
        "asgi": {"version": "3.0", "spec_version": "2.0"},
        "state": {},
    }
    incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    incoming.put_nowait({"type": "lifespan.startup"})
    incoming.put_nowait({"type": "lifespan.shutdown"})
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await asyncio.wait_for(target(scope, incoming.get, send), timeout=120)
    return sent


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


@pytest.mark.parametrize("threshold", [0.535, 0.0167])
def test_risk_levels_follow_model_threshold(threshold: float) -> None:
    warning_threshold = threshold * 0.5
    probabilities = [
        warning_threshold / 2,
        warning_threshold,
        (warning_threshold + threshold) / 2,
        threshold,
        min(1.0, threshold + (1.0 - threshold) / 2),
    ]

    levels = [
        risk_level_for_probability(probability, threshold, warning_ratio=0.5)
        for probability in probabilities
    ]

    assert levels == [
        "NORMAL",
        "WARNING",
        "WARNING",
        "CRITICAL",
        "CRITICAL",
    ]
    assert [
        level == "CRITICAL"
        for level in levels
    ] == [
        probability >= threshold
        for probability in probabilities
    ]
    assert risk_level_for_probability(0.688, 0.535) == "CRITICAL"


def test_risk_chart_threshold_lines_follow_model_metadata() -> None:
    history = pd.DataFrame(
        {
            "created_at": [datetime.now(UTC)],
            "failure_probability": [0.688],
            "risk_level": ["CRITICAL"],
        }
    )

    chart = build_risk_chart(
        history,
        "CNC-001",
        threshold=0.535,
        warning_ratio=0.5,
    )

    assert [shape.y0 for shape in chart.layout.shapes] == pytest.approx(
        [26.75, 53.5]
    )


@pytest.mark.asyncio
async def test_app_lifespan_startup_initializes_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет запуск и остановку приложения без автоматического создания схемы БД."""
    monkeypatch.setattr(settings, "kafka_enabled", False)
    monkeypatch.setattr(app_module.state, "inference_service", None)

    sent = await _run_asgi_lifespan(app_module.app)

    assert [message["type"] for message in sent] == [
        "lifespan.startup.complete",
        "lifespan.shutdown.complete",
    ]
    assert app_module.state.inference_service is not None
    assert app_module.state.inference_service.model_version == "v1"


@pytest.mark.asyncio
async def test_health_and_model_info_endpoints(
    api_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет системные пробы /healthz, /readyz и метаданные модели."""
    feature_store = AsyncMock()
    feature_store.health_check.return_value = True
    monkeypatch.setattr(app_module.state, "feature_store", feature_store)

    class _UnavailableDatabase:
        def connect(self) -> None:
            raise OSError("PostgreSQL is unavailable")

    monkeypatch.setattr(database_module, "engine", _UnavailableDatabase())

    health_res = await api_client.get("/healthz")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "ok"}

    ready_res = await api_client.get("/readyz")
    assert ready_res.status_code == 200
    assert ready_res.json()["status"] == "degraded"
    assert ready_res.json()["dependencies"]["database"] is False
    assert ready_res.json()["dependencies"]["ml_model"] is True
    feature_store.health_check.assert_awaited_once()

    info_res = await api_client.get("/api/v1/model/info")
    assert info_res.status_code == 200
    body = info_res.json()
    assert body["model_version"] == "baseline"
    assert body["threshold"] == pytest.approx(0.70)
    assert body["warning_ratio"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_feature_store_endpoint_awaits_async_redis(
    api_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feature_store = AsyncMock()
    feature_store.health_check.return_value = True
    feature_store.get_entity_features.return_value = {"torque_nm": 42.8}
    monkeypatch.setattr(app_module.state, "feature_store", feature_store)

    response = await api_client.get("/api/v1/feature-store/CNC-101")

    assert response.status_code == 200
    assert response.json() == {"torque_nm": 42.8}
    feature_store.health_check.assert_awaited_once()
    feature_store.get_entity_features.assert_awaited_once_with("CNC-101")


@pytest.mark.asyncio
async def test_predict_and_telemetry_idempotency(
    api_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет /predict, сохранение телеметрии и идемпотентность /telemetry/bulk."""
    feature_store = AsyncMock()
    feature_store.health_check.return_value = True
    monkeypatch.setattr(app_module.state, "feature_store", feature_store)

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
    feature_store.health_check.assert_awaited_once()
    feature_store.put_entity_features.assert_awaited_once()

    # Повторный bulk с тем же (equipment_id, timestamp) не создаёт дублей
    bulk_res = await api_client.post("/api/v1/telemetry/bulk", json={"items": [payload]})
    assert bulk_res.status_code == 200
    assert bulk_res.json()["received"] == 1
    assert bulk_res.json()["inserted"] == 0

    history_res = await api_client.get(
        "/api/v1/predictions",
        params={"equipment_id": "CNC-101"},
    )
    assert history_res.status_code == 200
    assert len(history_res.json()) >= 1

    summary_res = await api_client.get("/api/v1/fleet/summary")
    assert summary_res.status_code == 200
    assert summary_res.json()["total_equipment"] >= 1


@pytest.mark.asyncio
async def test_kafka_bus_process_message_and_alert_publishing(
    async_db_session: AsyncSession,
) -> None:
    """Проверяет, что Kafka-алерт зависит от predicted_failure, а не risk_level."""

    class _DummySessionCtx:
        async def __aenter__(self) -> AsyncSession:
            return async_db_session

        async def __aexit__(self, *args: object) -> None:
            return None

    def _mock_inference(_: dict[str, Any]) -> dict[str, Any]:
        return {
            "failure_probability": 0.688,
            "predicted_failure": 1,
            "risk_level": "WARNING",
            "threshold": 0.535,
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
        timestamp=datetime(2026, 12, 4, 15, 30, tzinfo=UTC),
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
