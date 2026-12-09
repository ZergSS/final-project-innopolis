"""Очистка данных и построение слоя cleaned.ai4i_clean (как в Python, так и через SQL).

Запуск:
    python -m etl.clean
    python -m etl.clean --from-raw-csv ml/data/ai4i2020.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from etl.load_raw import DEFAULT_DB_URL
from ml.config import CLEAN_DATASET_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("etl.clean")

SENSOR_BOUNDS: dict[str, tuple[float, float]] = {
    "air_temperature_k": (280.0, 330.0),
    "process_temperature_k": (290.0, 340.0),
    "rotational_speed_rpm": (500.0, 4000.0),
    "torque_nm": (0.0, 120.0),
    "tool_wear_min": (0.0, 350.0),
}


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Выполняет очистку датафрейма: дедупликация, обработка пропусков и фильтрация выбросов."""
    cleaned: pd.DataFrame = df.copy()

    # 1. Удаление полных дубликатов и дубликатов по UDI
    before_dedup: int = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["udi"], keep="last")
    logger.info("Удалено дубликатов по UDI: %d", before_dedup - len(cleaned))

    # 2. Нормализация строковых полей
    cleaned["product_id"] = cleaned["product_id"].astype(str).str.strip()
    cleaned["type"] = cleaned["type"].astype(str).str.strip().str.upper()
    cleaned = cleaned[cleaned["type"].isin(["L", "M", "H"])]

    # 3. Заполнение пропусков в флагах типов отказов нулями, удаление строк с NaN в ключевых датчиках
    failure_cols: list[str] = ["twf", "hdf", "pwf", "osf", "rnf"]
    for col in failure_cols:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna(0).astype(int)

    core_cols: list[str] = list(SENSOR_BOUNDS.keys()) + ["machine_failure"]
    before_na: int = len(cleaned)
    cleaned = cleaned.dropna(subset=core_cols)
    logger.info("Удалено записей с пропусками в ключевых признаках: %d", before_na - len(cleaned))

    # 4. Фильтрация нефизичных выбросов по границам датчиков
    before_bounds: int = len(cleaned)
    for col, (low, high) in SENSOR_BOUNDS.items():
        cleaned = cleaned[(cleaned[col] >= low) & (cleaned[col] <= high)]
    logger.info("Отфильтровано нефизичных выбросов: %d", before_bounds - len(cleaned))

    # 5. Приведение типов
    cleaned["udi"] = cleaned["udi"].astype(int)
    cleaned["rotational_speed_rpm"] = cleaned["rotational_speed_rpm"].astype(int)
    cleaned["tool_wear_min"] = cleaned["tool_wear_min"].astype(int)
    cleaned["machine_failure"] = cleaned["machine_failure"].astype(int)

    return cleaned.reset_index(drop=True)


def export_clean_csv(
    raw_csv_path: Path,
    export_csv_path: Path = CLEAN_DATASET_PATH,
) -> pd.DataFrame:
    """Строит очищенный CSV из raw CSV без подключения к PostgreSQL."""
    from etl.load_raw import COLUMN_RENAME_MAP

    raw_df = pd.read_csv(raw_csv_path).rename(columns=COLUMN_RENAME_MAP)
    cleaned = clean_dataframe(raw_df)
    export_csv_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(export_csv_path, index=False)
    logger.info(
        "Очищенный датасет сохранён в %s (%d строк)",
        export_csv_path,
        len(cleaned),
    )
    return cleaned


def run_clean_pipeline(
    db_url: str = DEFAULT_DB_URL,
    export_csv_path: Path | None = CLEAN_DATASET_PATH,
) -> pd.DataFrame:
    """Читает raw.ai4i_raw, выполняет очистку, сохраняет в cleaned.ai4i_clean и CSV."""
    engine = create_engine(db_url, future=True)
    raw_df: pd.DataFrame = pd.read_sql("SELECT * FROM raw.ai4i_raw ORDER BY udi", engine)
    logger.info("Прочитано из raw.ai4i_raw: %d строк", len(raw_df))

    cleaned_df: pd.DataFrame = clean_dataframe(raw_df)

    # Применяем SQL-трансформации слоёв (raw -> cleaned -> features -> enriched)
    layers_sql = Path("sql/layers.sql")
    if layers_sql.exists():
        with engine.begin() as conn:
            conn.execute(text(layers_sql.read_text(encoding="utf-8")))
        logger.info("Слои cleaned, features и enriched обновлены в PostgreSQL.")

    if export_csv_path:
        export_csv_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(export_csv_path, index=False)
        logger.info("Очищенный датасет сохранён в %s", export_csv_path)

    return cleaned_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Очистка AI4I 2020")
    parser.add_argument(
        "--from-raw-csv",
        type=Path,
        default=None,
        help="собрать clean.csv из сырого CSV без подключения к PostgreSQL",
    )
    args = parser.parse_args()
    if args.from_raw_csv:
        export_clean_csv(args.from_raw_csv)
    else:
        run_clean_pipeline()
