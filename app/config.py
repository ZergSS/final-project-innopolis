"""Конфигурация FastAPI-сервиса через переменные окружения (.env)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Параметры приложения, загружаемые из окружения и файла .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI4I Predictive Maintenance API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"

    # PostgreSQL
    database_url: str = (
        "postgresql+asyncpg://postgres:postgres@localhost:5432/predictive_maintenance"
    )
    sync_database_url: str = (
        "postgresql+psycopg2://postgres:postgres@localhost:5432/predictive_maintenance"
    )

    # Redis Online Feature Store
    redis_url: str = "redis://localhost:6379/0"

    # Kafka / Redpanda
    kafka_bootstrap_servers: str = "localhost:19092"
    kafka_telemetry_topic: str = "telemetry.raw"
    kafka_alerts_topic: str = "alerts.critical"
    kafka_consumer_group: str = "ai4i-inference-workers"
    kafka_enabled: bool = True

    # Пути к артефактам модели
    model_path: Path = Path("ml/models/model_v1.joblib")
    transformer_path: Path = Path("ml/models/transformer_v1.joblib")
    metadata_path: Path = Path("ml/models/metadata_v1.json")

    @property
    def serving_model_path(self) -> Path:
        """Путь к обслуживаемому артефакту модели.

        Бэкенд определяется полем `backend` в metadata, поэтому устаревшее `.pt`
        в MODEL_PATH разрешается в соседний `.joblib` с тем же именем.
        """
        if self.model_path.suffix == ".pt":
            return self.model_path.with_suffix(".joblib")
        return self.model_path


@lru_cache
def get_settings() -> Settings:
    """Возвращает кэшированный экземпляр настроек."""
    return Settings()


settings: Settings = get_settings()