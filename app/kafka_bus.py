
"""Интеграция с Kafka для потоковой обработки телеметрии и критических алертов."""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.errors import KafkaError
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.schemas import TelemetryCreate

logger = logging.getLogger("app.kafka_bus")


class KafkaEventBus:
    """Управляет жизненным циклом Kafka Producer и Consumer."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        inference_fn: Callable[[dict[str, Any]], dict[str, Any]],
        bootstrap_servers: str | None = None,
        telemetry_topic: str | None = None,
        alerts_topic: str | None = None,
        consumer_group_id: str | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.inference_fn = inference_fn
        self.bootstrap_servers = bootstrap_servers or getattr(
            settings, "kafka_bootstrap_servers", "redpanda:9092"
        )
        self.telemetry_topic = telemetry_topic or getattr(
            settings, "kafka_telemetry_topic", "telemetry.raw"
        )
        self.alerts_topic = alerts_topic or getattr(
            settings, "kafka_alerts_topic", "alerts.critical"
        )
        self.consumer_group_id = consumer_group_id or getattr(
            settings, "kafka_consumer_group", "ai4i-inference-workers"
        )

        self._producer: AIOKafkaProducer | None = None
        self._consumer: AIOKafkaConsumer | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False

    async def start(self) -> None:
        """Инициализирует producer/consumer и запускает фоновый цикл обработки."""
        try:
            self._producer = AIOKafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                acks="all",
                enable_idempotence=True,
                value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8") if k else None,
            )
            await self._producer.start()

            self._consumer = AIOKafkaConsumer(
                self.telemetry_topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.consumer_group_id,
                enable_auto_commit=False,
                auto_offset_reset="earliest",
                value_deserializer=lambda raw: json.loads(raw.decode("utf-8")),
            )
            await self._consumer.start()

            self._running = True
            self._worker_task = asyncio.create_task(
                self._consume_loop(),
                name="kafka-telemetry-consumer",
            )

            logger.info(
                "KafkaEventBus запущен (brokers=%s, topic=%s, group=%s)",
                self.bootstrap_servers,
                self.telemetry_topic,
                self.consumer_group_id,
            )
        except (KafkaError, OSError, TimeoutError) as exc:
            # Graceful degradation: API продолжает работать по REST.
            logger.warning(
                "Kafka недоступна при старте (%s). Потоковый воркер отключён.",
                exc,
            )
            await self.stop()

    async def stop(self) -> None:
        """Корректно останавливает consumer и producer."""
        self._running = False

        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

        if self._consumer is not None:
            await self._consumer.stop()
            self._consumer = None

        if self._producer is not None:
            await self._producer.stop()
            self._producer = None

    async def publish_alert(
        self,
        equipment_id: str,
        alert_payload: dict[str, Any],
        max_retries: int = 3,
    ) -> bool:
        """Асинхронно отправляет критический алерт с повторами при сбоях брокера."""
        if self._producer is None:
            logger.warning(
                "Producer не инициализирован, алерт для %s не отправлен",
                equipment_id,
            )
            return False

        for attempt in range(1, max_retries + 1):
            try:
                await self._producer.send_and_wait(
                    topic=self.alerts_topic,
                    key=equipment_id,
                    value=alert_payload,
                )
                return True
            except KafkaError as exc:
                logger.warning(
                    "Ошибка публикации алерта (попытка %d/%d): %s",
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    await asyncio.sleep(0.2 * attempt)

        return False

    async def process_single_message(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Валидирует сообщение, выполняет инференс и сохраняет результат в БД."""
        validated = TelemetryCreate.model_validate(payload)
        loop = asyncio.get_running_loop()

        # Неблокирующий вызов PyTorch-инференса в пуле потоков.
        prediction = await loop.run_in_executor(
            None,
            self.inference_fn,
            validated.model_dump(),
        )

        from app import crud  # локальный импорт во избежание циклических зависимостей

        async with self.session_factory() as session:
            saved = await crud.ingest_telemetry_with_prediction(
                session=session,
                telemetry_data=validated,
                prediction_data=prediction,
            )
            await session.commit()

        # Уведомляем только о действительно созданном прогнозе.
        # Повторная доставка сообщения не создаст повторный алерт.
        if (
            saved["prediction_created"]
            and saved["predicted_failure"] == 1
        ):
            alert_sent = await self.publish_alert(
                equipment_id=str(validated.equipment_id),
                alert_payload={
                    "event_type": "CRITICAL_FAILURE_RISK",
                    "equipment_id": saved["equipment_id"],
                    "timestamp": validated.timestamp.isoformat(),
                    "prediction_id": saved["prediction_id"],
                    "failure_probability": saved["failure_probability"],
                    "threshold": saved["threshold"],
                    "model_version": saved["model_version"],
                },
            )

            if not alert_sent:
                logger.error(
                    "Не удалось отправить критический алерт "
                    "для equipment_id=%s, prediction_id=%s",
                    saved["equipment_id"],
                    saved["prediction_id"],
                )

        return saved

    async def _consume_loop(self) -> None:
        """Читает сообщения и фиксирует offset после успешной обработки и записи в БД."""
        assert self._consumer is not None

        while self._running:
            try:
                async for msg in self._consumer:
                    if not self._running:
                        break

                    try:
                        await self.process_single_message(msg.value)

                        # Offset фиксируется после успешной обработки и commit БД.
                        await self._consumer.commit()

                    except (
                        KafkaError,
                        OSError,
                        RuntimeError,
                        SQLAlchemyError,
                        ValidationError,
                    ):
                        logger.exception(
                            "Ошибка обработки сообщения "
                            "(partition=%s, offset=%s)",
                            msg.partition,
                            msg.offset,
                        )

            except asyncio.CancelledError:
                break
            except (
                KafkaError,
                OSError,
                RuntimeError,
                SQLAlchemyError,
                TimeoutError,
                ValueError,
            ) as loop_exc:
                logger.warning(
                    "Сбой цикла Kafka consumer (%s), "
                    "переподключение через 2 с...",
                    loop_exc,
                )
                await asyncio.sleep(2.0)
