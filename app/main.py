"""FastAPI-приложение системы предиктивного обслуживания промышленного оборудования."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app import crud
from app.config import settings
from app.database import async_session_factory, check_db_health, get_db_session, init_db_models
from app.kafka_bus import KafkaEventBus
from app.schemas import (
    BulkIngestRequest,
    BulkIngestResponse,
    FleetSummaryResponse,
    ModelInfoResponse,
    PredictionHistoryItem,
    PredictionResponse,
    SensorFeaturesInput,
    TelemetryCreate,
)
from feature_store.online import FeatureStoreConfig, OnlineFeatureStore
from ml.inference import InferenceService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("app.main")


class AppState:
    """Контейнер разделяемых компонентов приложения (ML, Feature Store, Kafka)."""

    def __init__(self) -> None:
        self.inference_service: InferenceService | None = None
        self.feature_store: OnlineFeatureStore | None = None
        self.kafka_bus: KafkaEventBus | None = None


state = AppState()


def _predict_from_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Синхронный адаптер для вызова InferenceService из пула потоков."""
    if state.inference_service is None:
        raise RuntimeError("InferenceService не инициализирован.")
    return state.inference_service.predict_single(
        machine_type=payload["machine_type"],
        air_temperature_k=payload["air_temperature_k"],
        process_temperature_k=payload["process_temperature_k"],
        rotational_speed_rpm=payload["rotational_speed_rpm"],
        torque_nm=payload["torque_nm"],
        tool_wear_min=payload["tool_wear_min"],
    )


class AppLifespan:
    """Асинхронный менеджер жизненного цикла приложения FastAPI."""

    async def __aenter__(self) -> AppLifespan:
        await init_db_models()

        # 1. Загрузка ML-модели в отдельном потоке (не блокируем event loop)
        loop = asyncio.get_running_loop()
        try:
            state.inference_service = await loop.run_in_executor(
                None,
                lambda: InferenceService(
                    model_path=settings.model_path,
                    transformer_path=settings.transformer_path,
                    metadata_path=settings.metadata_path,
                ),
            )
        except Exception as exc:
            logger.error("Не удалось загрузить ML-модель при старте: %s", exc)
            state.inference_service = None

        # 2. Инициализация Online Feature Store (Redis)
        state.feature_store = OnlineFeatureStore(
            config=FeatureStoreConfig(redis_url=settings.redis_url)
        )

        # 3. Запуск Kafka Producer/Consumer (graceful degradation при недоступности брокера)
        if settings.kafka_enabled:
            state.kafka_bus = KafkaEventBus(
                session_factory=async_session_factory,
                inference_fn=_predict_from_dict,
                bootstrap_servers=settings.kafka_bootstrap_servers,
                telemetry_topic=settings.kafka_telemetry_topic,
                alerts_topic=settings.kafka_alerts_topic,
                consumer_group_id=settings.kafka_consumer_group,
            )
            await state.kafka_bus.start()

        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if state.kafka_bus is not None:
            await state.kafka_bus.stop()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lambda _: AppLifespan(),
    telemetry=False,
)


def get_inference_service() -> InferenceService:
    """Dependency для получения активного сервиса инференса."""
    if state.inference_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML-модель не загружена. Проверьте наличие артефактов в ml/models/.",
        )
    return state.inference_service


@app.get("/healthz", tags=["System"])
async def healthz() -> dict[str, str]:
    """Liveness-проба: подтверждает, что HTTP-сервер запущен."""
    return {"status": "ok"}


@app.get("/readyz", tags=["System"])
async def readyz() -> dict[str, Any]:
    """Readiness-проба: проверяет готовность модели, PostgreSQL и Redis."""
    db_ok = await check_db_health()
    model_ok = state.inference_service is not None
    redis_ok = state.feature_store.health_check() if state.feature_store is not None else False

    is_ready = db_ok and model_ok
    return {
        "status": "ready" if is_ready else "degraded",
        "dependencies": {
            "database": db_ok,
            "ml_model": model_ok,
            "redis_feature_store": redis_ok,
        },
    }


@app.get(f"{settings.api_prefix}/model/info", response_model=ModelInfoResponse, tags=["ML"])
async def get_model_info(
    service: InferenceService = Depends(get_inference_service),
) -> ModelInfoResponse:
    """Возвращает версию, порог классификации и метрики активной модели."""
    meta = service.metadata
    return ModelInfoResponse(
        model_version=service.model_version,
        architecture=str(meta.get("architecture", "BinaryClassifier")),
        threshold=service.threshold,
        features=list(meta.get("features