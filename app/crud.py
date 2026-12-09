
"""Асинхронные CRUD-операции для оборудования, телеметрии и прогнозов."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Equipment, PredictionRecord, Telemetry
from app.schemas import TelemetryCreate


def _dialect_insert(session: AsyncSession, model: Any) -> Any:
    """Возвращает dialect-specific INSERT (PostgreSQL или SQLite для тестов)."""
    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else "postgresql"

    if dialect_name == "sqlite":
        return sqlite_insert(model)

    return pg_insert(model)


async def ensure_equipment_exists(
    session: AsyncSession,
    equipment_id: str,
    machine_type: str = "M",
) -> None:
    """Идемпотентно регистрирует единицу оборудования в справочнике."""
    stmt = (
        _dialect_insert(session, Equipment)
        .values(
            equipment_id=str(equipment_id).strip(),
            machine_type=str(machine_type).strip().upper(),
            status="ACTIVE",
        )
        .on_conflict_do_nothing(index_elements=["equipment_id"])
    )

    await session.execute(stmt)


async def ingest_telemetry_with_prediction(
    session: AsyncSession,
    telemetry_data: TelemetryCreate,
    prediction_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Атомарно сохраняет телеметрию и связанный прогноз.

    Повторная доставка одного сообщения не создаёт дубликаты
    телеметрии и прогнозов для одной версии модели.
    """
    eq_id = str(telemetry_data.equipment_id).strip()
    m_type = str(telemetry_data.machine_type).strip().upper()
    ts = telemetry_data.timestamp or datetime.now(UTC)

    model_version = str(prediction_data.get("model_version", "v1"))

    await ensure_equipment_exists(
        session,
        equipment_id=eq_id,
        machine_type=m_type,
    )

    # Идемпотентная вставка телеметрии.
    telemetry_insert = (
        _dialect_insert(session, Telemetry)
        .values(
            equipment_id=eq_id,
            timestamp=ts,
            machine_type=m_type,
            air_temperature_k=float(telemetry_data.air_temperature_k),
            process_temperature_k=float(telemetry_data.process_temperature_k),
            rotational_speed_rpm=int(telemetry_data.rotational_speed_rpm),
            torque_nm=float(telemetry_data.torque_nm),
            tool_wear_min=int(telemetry_data.tool_wear_min),
        )
        .on_conflict_do_nothing(
            index_elements=["equipment_id", "timestamp"]
        )
    )

    await session.execute(telemetry_insert)

    # Получаем существующую или только что созданную запись телеметрии.
    tel_row = await session.scalar(
        select(Telemetry).where(
            Telemetry.equipment_id == eq_id,
            Telemetry.timestamp == ts,
        )
    )

    prediction_values = {
        "telemetry_id": tel_row.id if tel_row is not None else None,
        "equipment_id": eq_id,
        "failure_probability": float(
            prediction_data["failure_probability"]
        ),
        "predicted_failure": int(prediction_data["predicted_failure"]),
        "risk_level": str(
            prediction_data.get("risk_level", "NORMAL")
        ),
        "threshold": float(prediction_data["threshold"]),
        "model_version": model_version,
    }

    # Идемпотентная вставка прогноза.
    # Ограничение uq_predictions_telemetry_model не позволяет
    # создать повторный прогноз для той же телеметрии и версии модели.
    prediction_insert = (
        _dialect_insert(session, PredictionRecord)
        .values(**prediction_values)
        .on_conflict_do_nothing(
            index_elements=["telemetry_id", "model_version"]
        )
        .returning(PredictionRecord.id)
    )

    insert_result = await session.execute(prediction_insert)
    inserted_prediction_id = insert_result.scalar_one_or_none()

    prediction_created = inserted_prediction_id is not None

    # Получаем именно сохранённый прогноз:
    # новый — по id вставленной записи;
    # существующий — по уникальной паре telemetry_id/model_version.
    if inserted_prediction_id is not None:
        saved_prediction = await session.scalar(
            select(PredictionRecord).where(
                PredictionRecord.id == inserted_prediction_id
            )
        )
    elif tel_row is not None:
        saved_prediction = await session.scalar(
            select(PredictionRecord).where(
                PredictionRecord.telemetry_id == tel_row.id,
                PredictionRecord.model_version == model_version,
            )
        )
    else:
        # При NULL telemetry_id уникальное ограничение не предотвращает
        # дублирование в PostgreSQL и SQLite. В этом случае вставка
        # должна была вернуть id созданной записи.
        raise RuntimeError(
            "Не удалось получить сохранённый прогноз без telemetry_id"
        )

    if saved_prediction is None:
        raise RuntimeError(
            "Не удалось получить сохранённую запись прогноза"
        )

    return {
        "prediction_id": saved_prediction.id,
        "telemetry_id": tel_row.id if tel_row is not None else None,
        "equipment_id": eq_id,
        "failure_probability": saved_prediction.failure_probability,
        "predicted_failure": saved_prediction.predicted_failure,
        "risk_level": saved_prediction.risk_level,
        "threshold": saved_prediction.threshold,
        "model_version": saved_prediction.model_version,
        "prediction_created": prediction_created,
    }


async def bulk_ingest_telemetry(
    session: AsyncSession,
    items: Sequence[TelemetryCreate],
) -> int:
    """Идемпотентная пакетная вставка исторической телеметрии без дублей."""
    if not items:
        return 0

    for item in items:
        await ensure_equipment_exists(
            session,
            equipment_id=str(item.equipment_id),
            machine_type=str(item.machine_type),
        )

    rows = [
        {
            "equipment_id": str(item.equipment_id).strip(),
            "timestamp": item.timestamp or datetime.now(UTC),
            "machine_type": str(item.machine_type).strip().upper(),
            "air_temperature_k": float(item.air_temperature_k),
            "process_temperature_k": float(item.process_temperature_k),
            "rotational_speed_rpm": int(item.rotational_speed_rpm),
            "torque_nm": float(item.torque_nm),
            "tool_wear_min": int(item.tool_wear_min),
        }
        for item in items
    ]

    stmt = (
        _dialect_insert(session, Telemetry)
        .values(rows)
        .on_conflict_do_nothing(
            index_elements=["equipment_id", "timestamp"]
        )
    )

    result = await session.execute(stmt)
    return int(result.rowcount or 0)


async def get_recent_predictions(
    session: AsyncSession,
    equipment_id: str | None = None,
    limit: int = 50,
) -> list[PredictionRecord]:
    """Возвращает последние прогнозы по парку или по конкретному станку."""
    query = (
        select(PredictionRecord)
        .order_by(desc(PredictionRecord.created_at))
        .limit(limit)
    )

    if equipment_id:
        query = query.where(
            PredictionRecord.equipment_id == equipment_id.strip()
        )

    rows = await session.scalars(query)
    return list(rows.all())


async def get_fleet_summary(session: AsyncSession) -> dict[str, Any]:
    """Агрегированная сводка по состоянию оборудования для дашборда."""
    total_equipment = (
        await session.scalar(select(func.count(Equipment.equipment_id)))
        or 0
    )

    total_predictions = (
        await session.scalar(select(func.count(PredictionRecord.id)))
        or 0
    )

    critical_alerts = (
        await session.scalar(
            select(func.count(PredictionRecord.id)).where(
                PredictionRecord.predicted_failure == 1
            )
        )
        or 0
    )

    return {
        "total_equipment": int(total_equipment),
        "total_predictions": int(total_predictions),
        "critical_alerts": int(critical_alerts),
    }
