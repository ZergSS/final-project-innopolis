"""Online Feature Store на базе Redis для низколатентного чтения признаков в реальном времени.

Отвечает за:
1. Материализацию подготовленных векторов признаков из PostgreSQL (Offline Store) в Redis.
2. Быстрое чтение актуального состояния оборудования по `product_id` / `equipment_id`.
3. Сохранение обогащённых справочных метаданных оборудования.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import pandas as pd
import redis
import redis.asyncio as async_redis
from sqlalchemy import create_engine

logger = logging.getLogger("feature_store.online")

DEFAULT_REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DEFAULT_SYNC_DB_URL: str = os.getenv(
    "SYNC_DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/predictive_maintenance",
)


@dataclass(frozen=True, slots=True)
class FeatureStoreConfig:
    """Параметры подключения и TTL ключей Online Feature Store."""

    redis_url: str = DEFAULT_REDIS_URL
    key_prefix: str = "ai4i:features"
    ttl_seconds: int = 86400  # 24 часа


class OnlineFeatureStore:
    """Клиент Online Feature Store на базе Redis."""

    def __init__(
        self,
        config: FeatureStoreConfig | None = None,
        redis_client: redis.Redis[str] | None = None,
    ) -> None:
        self.config = config or FeatureStoreConfig()
        self.client: redis.Redis[str] = redis_client or redis.Redis.from_url(
            self.config.redis_url,
            decode_responses=True,
        )

    def _feature_key(self, entity_id: str) -> str:
        return f"{self.config.key_prefix}:entity:{entity_id.strip()}"

    def _spec_key(self, machine_type: str) -> str:
        return f"{self.config.key_prefix}:spec:{machine_type.strip().upper()}"

    def health_check(self) -> bool:
        """Проверяет доступность Redis."""
        try:
            return bool(self.client.ping())
        except redis.RedisError as exc:
            logger.warning("Redis недоступен: %s", exc)
            return False

    def put_entity_features(self, entity_id: str, features: dict[str, Any]) -> None:
        """Записывает вектор признаков единицы оборудования в Redis с TTL."""
        key = self._feature_key(entity_id)
        payload = json.dumps(features, ensure_ascii=False)
        self.client.setex(name=key, time=self.config.ttl_seconds, value=payload)

    def get_entity_features(self, entity_id: str) -> dict[str, Any] | None:
        """Возвращает последний материализованный вектор признаков по идентификатору оборудования."""
        raw_value = self.client.get(self._feature_key(entity_id))
        if raw_value is None:
            return None
        return json.loads(raw_value)

    def get_batch_features(self, entity_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Пакетное чтение признаков для списка единиц оборудования через Redis MGET."""
        if not entity_ids:
            return {}
        keys = [self._feature_key(eid) for eid in entity_ids]
        values = self.client.mget(keys)
        result: dict[str, dict[str, Any]] = {}
        for eid, raw_val in zip(entity_ids, values):
            if raw_val is not None:
                result[eid] = json.loads(raw_val)
        return result

    def put_machine_specs(self, specs_by_type: dict[str, dict[str, Any]]) -> None:
        """Сохраняет внешние технические нормативы по классам оборудования (L/M/H)."""
        pipe = self.client.pipeline(transaction=False)
        for m_type, spec_data in specs_by_type.items():
            pipe.set(self._spec_key(m_type), json.dumps(spec_data, ensure_ascii=False))
        pipe.execute()

    def get_machine_spec(self, machine_type: str) -> dict[str, Any] | None:
        """Возвращает справочные нормативы для класса оборудования (L/M/H)."""
        raw_value = self.client.get(self._spec_key(machine_type))
        return json.loads(raw_value) if raw_value is not None else None

    def materialize_from_postgres(
        self,
        db_url: str = DEFAULT_SYNC_DB_URL,
        limit: int | None = None,
        batch_size: int = 500,
    ) -> int:
        """Материализует векторы признаков из Offline Store (PostgreSQL) в Redis."""
        engine = create_engine(db_url, future=True)
        query = "SELECT * FROM features.v_online_feature_vectors"
        if limit is not None:
            query += f" LIMIT {int(limit)}"

        df = pd.read_sql(query, engine)
        records = df.to_dict(orient="records")

        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            pipe = self.client.pipeline(transaction=False)
            for row in chunk:
                entity_id = str(row["product_id"])
                pipe.setex(
                    name=self._feature_key(entity_id),
                    time=self.config.ttl_seconds,
                    value=json.dumps(row, ensure_ascii=False),
                )
            pipe.execute()

        logger.info("Материализовано %d векторов признаков в Online Feature Store", len(records))
        return len(records)


class AsyncOnlineFeatureStore:
    """Асинхронный Redis-клиент для использования из обработчиков FastAPI."""

    def __init__(
        self,
        config: FeatureStoreConfig | None = None,
        redis_client: async_redis.Redis[str] | None = None,
    ) -> None:
        self.config = config or FeatureStoreConfig()
        self.client: async_redis.Redis[str] = (
            redis_client
            if redis_client is not None
            else async_redis.Redis.from_url(
                self.config.redis_url,
                decode_responses=True,
            )
        )

    def _feature_key(self, entity_id: str) -> str:
        return f"{self.config.key_prefix}:entity:{entity_id.strip()}"

    async def health_check(self) -> bool:
        """Асинхронно проверяет доступность Redis."""
        try:
            return bool(await self.client.ping())
        except redis.RedisError as exc:
            logger.warning("Redis недоступен: %s", exc)
            return False

    async def put_entity_features(
        self,
        entity_id: str,
        features: dict[str, Any],
    ) -> None:
        """Асинхронно записывает вектор признаков с TTL."""
        await self.client.setex(
            name=self._feature_key(entity_id),
            time=self.config.ttl_seconds,
            value=json.dumps(features, ensure_ascii=False),
        )

    async def get_entity_features(self, entity_id: str) -> dict[str, Any] | None:
        """Асинхронно читает материализованный вектор признаков."""
        raw_value = await self.client.get(self._feature_key(entity_id))
        if raw_value is None:
            return None
        return json.loads(raw_value)

    async def aclose(self) -> None:
        """Закрывает соединения асинхронного Redis-клиента."""
        await self.client.aclose()