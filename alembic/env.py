
"""Конфигурация Alembic для асинхронного SQLAlchemy."""
from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import settings
from app.database import Base
from app import models  # noqa: F401 — регистрация ORM-моделей

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Метаданные всех ORM-моделей приложения.
target_metadata = Base.metadata

# URL берётся из настроек приложения (.env или переменных окружения).
# Экранирование % необходимо для ConfigParser.
database_url = settings.database_url.replace("%", "%%")


def run_migrations_offline() -> None:
    """Запуск миграций без создания подключения к БД."""
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Выполнение миграций через синхронное соединение."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Создание асинхронного подключения и запуск миграций."""
    configuration = config.get_section(config.config_ini_section, {})

    # Используем URL из настроек приложения.
    configuration["sqlalchemy.url"] = database_url

    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    """Запуск миграций с подключением к БД."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
