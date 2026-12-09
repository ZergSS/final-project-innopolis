
"""Симулятор потока телеметрии: публикует показания датчиков в Kafka.

Параметры распределений взяты из датасета AI4I 2020 (range по воздушной и
процессной температуре, оборотам, моменту и износу), поэтому нагрузка похожа
на реальный поток, а не на случайный шум.

Запуск:
    python -m simulator.worker --interval 2 --equipment 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
from datetime import datetime, timezone
from typing import Any

from aiokafka import AIOKafkaProducer

logger = logging.getLogger("simulator")

MACHINE_TYPES = ("L", "M", "H")
TYPE_WEIGHTS = (0.6, 0.3, 0.1)


def generate_reading(
    rng: random.Random,
    equipment_id: str,
    wear: float,
) -> dict[str, Any]:
    """Строит одно показание датчиков в формате ``TelemetryCreate``."""
    air_temperature = rng.gauss(300.0, 2.0)
    process_temperature = air_temperature + rng.gauss(10.0, 1.2)

    return {
        "equipment_id": equipment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine_type": rng.choices(
            MACHINE_TYPES,
            weights=TYPE_WEIGHTS,
            k=1,
        )[0],
        "air_temperature_k": round(air_temperature, 1),
        "process_temperature_k": round(process_temperature, 1),
        "rotational_speed_rpm": int(rng.gauss(1540, 180)),
        "torque_nm": round(max(3.0, rng.gauss(40.0, 10.0)), 1),
        "tool_wear_min": int(wear),
    }


async def run(
    equipment_count: int,
    interval: float,
    bootstrap: str,
    topic: str,
    seed: int,
) -> None:
    rng = random.Random(seed)

    wear = {
        f"CNC-{index:03d}": float(rng.randint(0, 200))
        for index in range(1, equipment_count + 1)
    }

    producer = AIOKafkaProducer(
        bootstrap_servers=bootstrap,
        value_serializer=lambda payload: json.dumps(payload).encode("utf-8"),
    )

    await producer.start()

    logger.info(
        "Симулятор запущен: %s станков, топик %s, интервал %.1f с",
        equipment_count,
        topic,
        interval,
    )

    try:
        while True:
            for equipment_id, current_wear in wear.items():
                payload = generate_reading(
                    rng,
                    equipment_id,
                    current_wear,
                )

                await producer.send_and_wait(
                    topic=topic,
                    key=equipment_id.encode("utf-8"),
                    value=payload,
                )

                # Износ растёт линейно, после 220 минут инструмент меняют.
                wear[equipment_id] = (
                    0.0
                    if current_wear >= 220
                    else current_wear + rng.uniform(0, 0.6)
                )

            await asyncio.sleep(interval)

    finally:
        await producer.stop()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--interval",
        type=float,
        default=float(os.getenv("SIMULATOR_INTERVAL_SEC", 2.0)),
    )
    parser.add_argument(
        "--equipment",
        type=int,
        default=10,
        help="сколько станков эмулировать",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bootstrap",
        default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "redpanda:9092"),
        help="адрес брокера",
    )
    parser.add_argument(
        "--topic",
        default=os.getenv("KAFKA_TELEMETRY_TOPIC", "telemetry.raw"),
    )

    args = parser.parse_args()

    asyncio.run(
        run(
            args.equipment,
            args.interval,
            args.bootstrap,
            args.topic,
            args.seed,
        )
    )


if __name__ == "__main__":
    main()
