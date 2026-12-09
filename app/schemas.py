"""Pydantic v2 схемы запросов и ответов с валидацией физических диапазонов датчиков."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SensorFeaturesInput(BaseModel):
    """Базовый вектор показаний датчиков для прогнозирования отказа."""

    machine_type: Literal["L", "M", "H"] = Field(
        ...,
        description="Класс качества детали/оборудования (L — низкий, M — средний, H — высокий)",
        examples=["M"],
    )
    air_temperature_k: float = Field(
        ...,
        ge=250.0,
        le=350.0,
        description="Температура окружающей среды [K]",
        examples=[298.1],
    )
    process_temperature_k: float = Field(
        ...,
        ge=250.0,
        le=400.0,
        description="Температура технологического процесса [K]",
        examples=[308.6],
    )
    rotational_speed_rpm: int = Field(
        ...,
        ge=500,
        le=4000,
        description="Частота вращения шпинделя [об/мин]",
        examples=[1551],
    )
    torque_nm: float = Field(
        ...,
        ge=0.0,
        le=120.0,
        description="Крутящий момент [Н·м]",
        examples=[42.8],
    )
    tool_wear_min: int = Field(
        ...,
        ge=0,
        le=350,
        description="Накопленный износ режущего инструмента [мин]",
        examples=[108],
    )

    @field_validator("machine_type", mode="before")
    @classmethod
    def normalize_machine_type(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip().upper()
        return str(value)

    @model_validator(mode="after")
    def validate_thermodynamics(self) -> SensorFeaturesInput:
        if self.process_temperature_k < self.air_temperature_k:
            raise ValueError(
                "Температура процесса (process_temperature_k) не может быть ниже температуры воздуха (air_temperature_k)."
            )
        return self


class TelemetryCreate(SensorFeaturesInput):
    """Входящий пакет телеметрии от станка или Kafka-топика."""

    equipment_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Уникальный идентификатор единицы оборудования",
        examples=["CNC-001"],
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Временная метка снятия показаний (UTC)",
    )


class PredictionResponse(BaseModel):
    """Ответ сервиса прогнозирования отказа."""

    equipment_id: str | None = None
    failure_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_failure: int = Field(..., ge=0, le=1)
    risk_level: Literal["NORMAL", "WARNING", "CRITICAL"]
    threshold: float
    model_version: str
    latency_ms: float | None = None
    prediction_id: int | None = None
    telemetry_id: int | None = None


class PredictionHistoryItem(BaseModel):
    """Элемент истории прогнозов из PostgreSQL."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    telemetry_id: int | None
    equipment_id: str
    failure_probability: float
    predicted_failure: int
    risk_level: str
    threshold: float
    model_version: str
    created_at: datetime


class BulkIngestRequest(BaseModel):
    """Пакетная загрузка телеметрии."""

    items: list[TelemetryCreate] = Field(..., min_length=1, max_length=5000)


class BulkIngestResponse(BaseModel):
    """Результат пакетной загрузки телеметрии."""

    received: int
    inserted: int


class FleetSummaryResponse(BaseModel):
    """Сводка состояния парка оборудования для дашборда."""

    total_equipment: int
    total_predictions: int
    critical_alerts: int


class ModelInfoResponse(BaseModel):
    """Метаданные активной ML-модели."""

    model_version: str
    architecture: str
    threshold: float
    warning_ratio: float = Field(..., gt=0.0, lt=1.0)
    features: list[str]
    test_metrics: dict[str, Any]
    inference_latency_ms: float | None = None