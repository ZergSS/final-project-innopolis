
"""ORM-модели SQLAlchemy 2.0 для справочника оборудования, телеметрии и прогнозов."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Equipment(Base):
    """Единица промышленного оборудования."""

    __tablename__ = "equipment"

    equipment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    machine_type: Mapped[str] = mapped_column(String(1), nullable=False, default="M")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    telemetry_records: Mapped[list[Telemetry]] = relationship(
        back_populates="equipment", cascade="all, delete-orphan"
    )
    predictions: Mapped[list[PredictionRecord]] = relationship(
        back_populates="equipment", cascade="all, delete-orphan"
    )


class Telemetry(Base):
    """Замер показаний датчиков оборудования."""

    __tablename__ = "telemetry"
    __table_args__ = (
        UniqueConstraint(
            "equipment_id",
            "timestamp",
            name="uq_telemetry_equipment_ts",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    equipment_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("equipment.equipment_id", ondelete="CASCADE"), index=True
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, index=True
    )
    machine_type: Mapped[str] = mapped_column(String(1), nullable=False)
    air_temperature_k: Mapped[float] = mapped_column(Float, nullable=False)
    process_temperature_k: Mapped[float] = mapped_column(Float, nullable=False)
    rotational_speed_rpm: Mapped[int] = mapped_column(Integer, nullable=False)
    torque_nm: Mapped[float] = mapped_column(Float, nullable=False)
    tool_wear_min: Mapped[int] = mapped_column(Integer, nullable=False)

    equipment: Mapped[Equipment] = relationship(back_populates="telemetry_records")


class PredictionRecord(Base):
    """Результат прогнозирования отказа модели для телеметрии."""

    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint(
            "telemetry_id",
            "model_version",
            name="uq_predictions_telemetry_model",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    telemetry_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("telemetry.id", ondelete="SET NULL"), nullable=True
    )
    equipment_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("equipment.equipment_id", ondelete="CASCADE"), index=True
    )
    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_failure: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False, default="NORMAL")
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, index=True
    )

    equipment: Mapped[Equipment] = relationship(back_populates="predictions")
