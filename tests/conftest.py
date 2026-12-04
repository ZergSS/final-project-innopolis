"""Общие фикстуры pytest для тестирования FastAPI, SQLAlchemy, ML и Feature Store."""
from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base, get_db_session
from app.main import app, state
from ml.inference import InferenceService
from ml.train import train_pipeline


@pytest.fixture(scope="session")
def synthetic_ai4i_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Генерирует детерминированный мини-датасет AI4I (300 строк) для быстрых тестов ML."""
    rng = np.random.default_rng(42)
    n = 300
    types = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air_temp = rng.normal(300.0, 1.8, size=n).round(1)
    proc_temp = (air_temp + rng.normal(10.0, 0.9, size=n)).round(1)
    rpm = rng.integers(1200, 2600, size=n)
    torque = rng.normal(40.0, 9.5, size=n).clip(10.0, 75.0).round(1)
    wear = rng.integers(0, 240, size=n)

    # Имитируем физические режимы отказов (~8% положительного класса для стабильного сплита)
    failure = ((torque * wear > 9500) | (proc_temp - air_temp < 8.4)).astype(int)
    twf = ((wear > 215) & (failure == 1)).astype(int)
    hdf = ((proc_temp - air_temp < 8.4) & (failure == 1)).astype(int)
    pwf = np.zeros(n, dtype=int)
    osf = ((torque * wear > 9500) & (failure == 1)).astype(int)
    rnf = np.zeros(n, dtype=int)

    df = pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"{t}{10000 + i}" for i, t in enumerate(types)],
            "Type": types,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": proc_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
            "Machine failure": failure,
            "TWF": twf,
            "HDF": hdf,
            "PWF": pwf,
            "OSF": osf,
            "RNF": rnf,
        }
    )

    tmp_dir = tmp_path_factory.mktemp("ai4i_data")
    csv_path = tmp_dir / "ai4i_test.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(scope="session")
def trained_artifacts(
    synthetic_ai4i_csv: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Обучает модель во временной директории один раз на тестовую сессию."""
    out_dir = tmp_path_factory.mktemp("artifacts")
    model_path = out_dir / "model_v1.pt"
    transformer_path = out_dir / "transformer_v1.joblib"
    metadata_path = out_dir / "metadata_v1.json"

    metadata = train_pipeline(
        dataset_path=synthetic_ai4i_csv,
        model_path=model_path,
        transformer_path=transformer_path,
        metadata_path=metadata_path,
        plots_dir=out_dir / "plots",
        epochs=6,
        batch_size=32,
        patience=3,
        fixed_business_threshold=0.70,
        seed=42,
    )
    return {
        "metadata": metadata,
        "model_path": model_path,
        "transformer_path": transformer_path,
        "metadata_path": metadata_path,
        "csv_path": synthetic_ai4i_csv,
    }


@pytest_asyncio.fixture
async def async_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Создаёт изолированную in-memory SQLite БД для каждого асинхронного теста."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    await engine.dispose()


@pytest_asyncio.fixture
async def api_client(
    async_db_session: AsyncSession,
    trained_artifacts: dict[str, Any],
) -> AsyncGenerator[AsyncClient, None]:
    """HTTP-клиент FastAPI с подменой сессии БД и загруженной тестовой ML-моделью."""

    async def _override_session() -> AsyncGenerator[AsyncSession, None]:
        yield async_db_session
        await async_db_session.commit()

    app.dependency_overrides[get_db_session] = _override_session
    state.inference_service = InferenceService(
        model_path=trained_artifacts["model_path"],
        transformer_path=trained_artifacts["transformer_path"],
        metadata_path=trained_artifacts["metadata_path"],
        device="cpu",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    app.dependency_overrides.clear()