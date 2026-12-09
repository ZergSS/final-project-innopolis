"""Загрузка исходного CSV-файла AI4I 2020 в слой raw.ai4i_raw PostgreSQL.

Запуск:
    python -m etl.load_raw --csv data/raw/ai4i2020.csv
"""
from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("etl.load_raw")

DEFAULT_DB_URL: str = os.getenv(
    "SYNC_DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/predictive_maintenance",
)
DEFAULT_CSV_PATH: Path = Path("data/raw/ai4i2020.csv")
FALLBACK_CSV_PATH: Path = Path("ml/data/ai4i2020.csv")

COLUMN_RENAME_MAP: dict[str, str] = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}


def resolve_csv_path(csv_path: Path | None = None) -> Path:
    """Определяет путь к исходному датасету AI4I 2020."""
    if csv_path and csv_path.exists():
        return csv_path
    if DEFAULT_CSV_PATH.exists():
        return DEFAULT_CSV_PATH
    if FALLBACK_CSV_PATH.exists():
        return FALLBACK_CSV_PATH
    raise FileNotFoundError(
        f"Датасет не найден ни по пути {DEFAULT_CSV_PATH}, ни по пути {FALLBACK_CSV_PATH}."
    )


def apply_sql_file(engine: Engine, sql_path: Path) -> None:
    """Выполняет SQL-скрипт в транзакции."""
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL-файл не найден: {sql_path}")
    sql_content: str = sql_path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql_content))
    logger.info("SQL-скрипт успешно применён: %s", sql_path)


ALIASES_MAP: dict[str, str] = {
    "UID": "UDI",
    "Air temperature": "Air temperature [K]",
    "Process temperature": "Process temperature [K]",
    "Rotational speed": "Rotational speed [rpm]",
    "Torque": "Torque [Nm]",
    "Tool wear": "Tool wear [min]",
}


def load_csv_to_raw(
    csv_path: Path,
    db_url: str = DEFAULT_DB_URL,
    schema_sql_path: Path | None = Path("sql/schema.sql"),
) -> int:
    """Загружает CSV в таблицу raw.ai4i_raw с идемпотентным обновлением."""
    resolved_csv: Path = resolve_csv_path(csv_path)
    logger.info("Чтение исходного датасета: %s", resolved_csv)

    df: pd.DataFrame = pd.read_csv(resolved_csv).rename(columns=ALIASES_MAP)
    missing_cols: Sequence[str] = [c for c in COLUMN_RENAME_MAP if c not in df.columns]
    if missing_cols:
        raise ValueError(f"В CSV отсутствуют ожидаемые колонки: {missing_cols}")

    df_renamed: pd.DataFrame = df[list(COLUMN_RENAME_MAP.keys())].rename(columns=COLUMN_RENAME_MAP)
    engine: Engine = create_engine(db_url, future=True)

    if schema_sql_path and schema_sql_path.exists():
        apply_sql_file(engine, schema_sql_path)

    records: list[dict[str, object]] = df_renamed.to_dict(orient="records")
    upsert_sql = text(
        """
        INSERT INTO raw.ai4i_raw (
            udi, product_id, type,
            air_temperature_k, process_temperature_k,
            rotational_speed_rpm, torque_nm, tool_wear_min,
            machine_failure, twf, hdf, pwf, osf, rnf
        ) VALUES (
            :udi, :product_id, :type,
            :air_temperature_k, :process_temperature_k,
            :rotational_speed_rpm, :torque_nm, :tool_wear_min,
            :machine_failure, :twf, :hdf, :pwf, :osf, :rnf
        )
        ON CONFLICT (udi) DO UPDATE SET
            product_id = EXCLUDED.product_id,
            type = EXCLUDED.type,
            air_temperature_k = EXCLUDED.air_temperature_k,
            process_temperature_k = EXCLUDED.process_temperature_k,
            rotational_speed_rpm = EXCLUDED.rotational_speed_rpm,
            torque_nm = EXCLUDED.torque_nm,
            tool_wear_min = EXCLUDED.tool_wear_min,
            machine_failure = EXCLUDED.machine_failure,
            twf = EXCLUDED.twf,
            hdf = EXCLUDED.hdf,
            pwf = EXCLUDED.pwf,
            osf = EXCLUDED.osf,
            rnf = EXCLUDED.rnf,
            loaded_at = NOW();
        """
    )

    with engine.begin() as conn:
        conn.execute(upsert_sql, records)
        count_res = conn.execute(text("SELECT COUNT(*) FROM raw.ai4i_raw")).scalar_one()

    logger.info("Загрузка в raw.ai4i_raw завершена. Всего записей в таблице: %d", count_res)
    return int(count_res)


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка AI4I 2020 CSV в PostgreSQL (Raw Layer)")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Путь к ai4i2020.csv")
    parser.add_argument("--db-url", type=str, default=DEFAULT_DB_URL, help="SQLAlchemy sync DB URL")
    parser.add_argument(
        "--schema-sql",
        type=Path,
        default=Path("sql/schema.sql"),
        help="Путь к DDL-скрипту sql/schema.sql",
    )
    args = parser.parse_args()
    load_csv_to_raw(csv_path=args.csv, db_url=args.db_url, schema_sql_path=args.schema_sql)


if __name__ == "__main__":
    main()
