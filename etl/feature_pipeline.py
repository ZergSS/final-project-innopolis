"""Пайплайн формирования витрины признаков (Features & Enriched Layers) и сэмплов.

Запуск:
    python -m etl.feature_pipeline
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from etl.load_raw import DEFAULT_DB_URL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("etl.feature_pipeline")

TYPE_ORDINAL_MAP: dict[str, int] = {"L": 0, "M": 1, "H": 2}
TYPE_WEAR_LIMIT_MAP: dict[int, float] = {0: 200.0, 1: 220.0, 2: 240.0}

RAW_FEATURE_COLUMNS: list[str] = [
    "type_encoded",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

ENRICHED_FEATURE_COLUMNS: list[str] = RAW_FEATURE_COLUMNS + [
    "temp_delta_k",
    "mechanical_power_w",
    "torque_wear_product",
    "wear_rate_norm",
]


def build_features_df(cleaned_df: pd.DataFrame, include_enriched: bool = False) -> pd.DataFrame:
    """Формирует базовые признаки (ADR-1, ADR-2) и опционально вычисляемые признаки (H5)."""
    df: pd.DataFrame = cleaned_df.copy()
    df["type_encoded"] = df["type"].map(TYPE_ORDINAL_MAP).astype(int)

    if include_enriched:
        df["temp_delta_k"] = (df["process_temperature_k"] - df["air_temperature_k"]).round(4)
        df["mechanical_power_w"] = (
            df["torque_nm"] * df["rotational_speed_rpm"] * 2.0 * np.pi / 60.0
        ).round(4)
        df["torque_wear_product"] = (df["torque_nm"] * df["tool_wear_min"]).round(4)
        wear_limit = df["type_encoded"].map(TYPE_WEAR_LIMIT_MAP)
        df["wear_rate_norm"] = (df["tool_wear_min"] / wear_limit).round(4)
        cols = ["udi", "product_id"] + ENRICHED_FEATURE_COLUMNS + ["machine_failure"]
    else:
        cols = ["udi", "product_id"] + RAW_FEATURE_COLUMNS + ["machine_failure"]

    return df[cols].reset_index(drop=True)


def export_feature_datasets(
    db_url: str = DEFAULT_DB_URL,
    processed_dir: Path = Path("data/processed"),
    samples_dir: Path = Path("data/samples"),
) -> None:
    """Выгружает слои features и enriched из PostgreSQL и формирует сэмплы для тестов/API."""
    engine = create_engine(db_url, future=True)

    features_df = pd.read_sql("SELECT * FROM features.ai4i_features ORDER BY udi", engine)
    enriched_df = pd.read_sql("SELECT * FROM enriched.ai4i_enriched ORDER BY udi", engine)

    processed_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    features_df.to_csv(processed_dir / "ai4i_features.csv", index=False)
    enriched_df.to_csv(processed_dir / "ai4i_enriched.csv", index=False)

    # Сбалансированный сэмпл (50 норма + 50 отказ) для быстрой проверки API и интеграционных тестов
    normal_sample = features_df[features_df["machine_failure"] == 0].head(50)
    failure_sample = features_df[features_df["machine_failure"] == 1].head(50)
    sample_df = pd.concat([normal_sample, failure_sample], ignore_index=True)
    sample_df.to_csv(samples_dir / "ai4i_sample_100.csv", index=False)

    logger.info(
        "Экспорт завершён: features=%d, enriched=%d, sample=%d",
        len(features_df),
        len(enriched_df),
        len(sample_df),
    )


if __name__ == "__main__":
    export_feature_datasets()
