
"""FastAPI-приложение системы предиктивного обслуживания промышленного оборудования."""
from __future__ import annotations

import asyncio
import logging
import pickle
import time
from types import TracebackType
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app import crud
from app.config import settings
from app.database import async_session_factory, check_db_health, get_db_session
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
from feature_store.online import AsyncOnlineFeatureStore, FeatureStoreConfig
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
        self.feature_store: AsyncOnlineFeatureStore | None = None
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

    async def __aenter__(self) -> None:
        # Схема БД управляется Alembic отдельно от запуска FastAPI.

        # 1. Загрузка ML-модели в отдельном потоке (не блокируем event loop).
        loop = asyncio.get_running_loop()
        try:
            state.inference_service = await loop.run_in_executor(
                None,
                lambda: InferenceService(
                    model_path=settings.serving_model_path,
                    transformer_path=settings.transformer_path,
                    metadata_path=settings.metadata_path,
                ),
            )
        except (
            AttributeError,
            EOFError,
            ImportError,
            KeyError,
            OSError,
            pickle.UnpicklingError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            logger.error("Не удалось загрузить ML-модель при старте: %s", exc)
            state.inference_service = None

        # 2. Инициализация Online Feature Store (Redis).
        state.feature_store = AsyncOnlineFeatureStore(
            config=FeatureStoreConfig(redis_url=settings.redis_url)
        )

        # 3. Запуск Kafka Producer/Consumer
        # (graceful degradation при недоступности брокера).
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

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if state.kafka_bus is not None:
            await state.kafka_bus.stop()
        feature_store = state.feature_store
        state.feature_store = None
        if feature_store is not None:
            await feature_store.aclose()


def app_lifespan(_: FastAPI) -> AppLifespan:
    """Фабрика менеджера жизненного цикла для FastAPI.

    Starlette ожидает от callable ``lifespan`` асинхронный контекстный менеджер,
    а его ``__aenter__`` обязан вернуть ``dict`` состояния приложения или ``None``.
    """
    return AppLifespan()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=app_lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False},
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
    redis_ok = (
        await state.feature_store.health_check()
        if state.feature_store is not None
        else False
    )

    is_ready = db_ok and model_ok
    return {
        "status": "ready" if is_ready else "degraded",
        "dependencies": {
            "database": db_ok,
            "ml_model": model_ok,
            "redis_feature_store": redis_ok,
        },
    }


@app.get(
    f"{settings.api_prefix}/model/info",
    response_model=ModelInfoResponse,
    tags=["ML"],
)
async def get_model_info(
    service: Annotated[InferenceService, Depends(get_inference_service)],
) -> ModelInfoResponse:
    """Возвращает версию, порог классификации и метрики активной модели."""
    meta = service.metadata
    return ModelInfoResponse(
        model_version=service.model_version,
        architecture=str(meta.get("architecture", "BinaryClassifier")),
        threshold=service.threshold,
        warning_ratio=service.warning_ratio,
        features=list(meta.get("features", [])),
        test_metrics=dict(meta.get("test_metrics", {})),
        inference_latency_ms=meta.get("inference_latency_ms"),
    )


@app.post(
    f"{settings.api_prefix}/model/reload",
    response_model=ModelInfoResponse,
    tags=["ML"],
)
async def reload_model() -> ModelInfoResponse:
    """Горячая перезагрузка артефактов модели без остановки API (для CT-пайплайна)."""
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
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка перезагрузки модели: {exc}",
        ) from exc

    return await get_model_info(state.inference_service)


@app.post(
    f"{settings.api_prefix}/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
)
async def predict_only(
    payload: SensorFeaturesInput,
    service: Annotated[InferenceService, Depends(get_inference_service)],
) -> PredictionResponse:
    """Выполняет прогноз по вектору датчиков без записи в БД."""
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    raw_result = await loop.run_in_executor(
        None,
        lambda: service.predict_single(
            machine_type=payload.machine_type,
            air_temperature_k=payload.air_temperature_k,
            process_temperature_k=payload.process_temperature_k,
            rotational_speed_rpm=payload.rotational_speed_rpm,
            torque_nm=payload.torque_nm,
            tool_wear_min=payload.tool_wear_min,
        ),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return PredictionResponse(
        failure_probability=raw_result["failure_probability"],
        predicted_failure=raw_result["predicted_failure"],
        risk_level=raw_result["risk_level"],
        threshold=raw_result["threshold"],
        model_version=raw_result["model_version"],
        latency_ms=latency_ms,
    )


@app.post(
    f"{settings.api_prefix}/telemetry",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Telemetry"],
)
async def ingest_telemetry(
    payload: TelemetryCreate,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    service: Annotated[InferenceService, Depends(get_inference_service)],
) -> PredictionResponse:
    """Принимает замер телеметрии, рассчитывает прогноз и сохраняет оба события в PostgreSQL."""
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    raw_result = await loop.run_in_executor(
        None,
        lambda: service.predict_single(
            machine_type=payload.machine_type,
            air_temperature_k=payload.air_temperature_k,
            process_temperature_k=payload.process_temperature_k,
            rotational_speed_rpm=payload.rotational_speed_rpm,
            torque_nm=payload.torque_nm,
            tool_wear_min=payload.tool_wear_min,
        ),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    saved = await crud.ingest_telemetry_with_prediction(
        session=session,
        telemetry_data=payload,
        prediction_data=raw_result,
    )

    if (
        state.feature_store is not None
        and await state.feature_store.health_check()
    ):
        await state.feature_store.put_entity_features(
            entity_id=payload.equipment_id,
            features={
                "equipment_id": payload.equipment_id,
                "machine_type": payload.machine_type,
                "air_temperature_k": payload.air_temperature_k,
                "process_temperature_k": payload.process_temperature_k,
                "rotational_speed_rpm": payload.rotational_speed_rpm,
                "torque_nm": payload.torque_nm,
                "tool_wear_min": payload.tool_wear_min,
                "failure_probability": raw_result["failure_probability"],
                "risk_level": raw_result["risk_level"],
            },
        )

    return PredictionResponse(
        equipment_id=payload.equipment_id,
        failure_probability=raw_result["failure_probability"],
        predicted_failure=raw_result["predicted_failure"],
        risk_level=raw_result["risk_level"],
        threshold=raw_result["threshold"],
        model_version=raw_result["model_version"],
        latency_ms=latency_ms,
        prediction_id=saved.get("prediction_id"),
        telemetry_id=saved.get("telemetry_id"),
    )


@app.post(
    f"{settings.api_prefix}/telemetry/bulk",
    response_model=BulkIngestResponse,
    tags=["Telemetry"],
)
async def bulk_ingest(
    payload: BulkIngestRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> BulkIngestResponse:
    """Идемпотентная пакетная загрузка телеметрии без создания дублей."""
    inserted = await crud.bulk_ingest_telemetry(
        session=session,
        items=payload.items,
    )
    return BulkIngestResponse(
        received=len(payload.items),
        inserted=inserted,
    )


@app.get(
    f"{settings.api_prefix}/predictions",
    response_model=list[PredictionHistoryItem],
    tags=["Telemetry"],
)
async def list_predictions(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    equipment_id: str | None = Query(
        default=None,
        description="Фильтр по идентификатору станка",
    ),
    limit: int = Query(default=50, ge=1, le=500),
) -> list[PredictionHistoryItem]:
    """Возвращает историю прогнозов модели."""
    records = await crud.get_recent_predictions(
        session=session,
        equipment_id=equipment_id,
        limit=limit,
    )
    return [PredictionHistoryItem.model_validate(record) for record in records]


@app.get(
    f"{settings.api_prefix}/fleet/summary",
    response_model=FleetSummaryResponse,
    tags=["Telemetry"],
)
async def fleet_summary(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> FleetSummaryResponse:
    """Возвращает агрегированную статистику по парку оборудования."""
    summary = await crud.get_fleet_summary(session=session)
    return FleetSummaryResponse(**summary)


@app.get(
    f"{settings.api_prefix}/feature-store/{{equipment_id}}",
    tags=["Feature Store"],
)
async def get_online_features(equipment_id: str) -> dict[str, Any]:
    """Читает актуальный вектор признаков станка из Redis Online Feature Store."""
    if (
        state.feature_store is None
        or not await state.feature_store.health_check()
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Online Feature Store (Redis) недоступен.",
        )

    features = await state.feature_store.get_entity_features(equipment_id)
    if features is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Признаки для оборудования '{equipment_id}' не найдены в Online Store.",
        )
    return features
