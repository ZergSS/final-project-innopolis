"""Асинхронное подключение к БД (SQLAlchemy 2.0 + asyncpg) и проверка доступности."""
from __future__ import annotations

import logging
from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings

logger = logging.getLogger("app.database")


class Base(DeclarativeBase):
    """Базовый класс декларативных ORM-моделей."""


engine: AsyncEngine = create_async_engine(
    settings.database_url,
    future=True,
    pool_pre_ping=True,
)

async_session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency-генератор асинхронной сессии для эндпоинтов FastAPI."""
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db_models() -> None:
    """Создаёт таблицы приложения в БД при первом запуске (идемпотентно)."""
    from app import models  # noqa: F401

    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Таблицы БД успешно проверены/инициализированы.")
    except Exception as exc:
        logger.warning("Не удалось инициализировать таблицы БД при старте: %s", exc)


async def check_db_health() -> bool:
    """Проверяет доступность PostgreSQL через SELECT 1."""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.warning("Проверка доступности БД завершилась ошибкой: %s", exc)
        return False