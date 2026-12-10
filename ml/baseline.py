"""Baseline-модели для AI4I 2020 Predictive Maintenance.

Запуск:
    python -m ml.baseline
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml.config import CLEAN_DATASET_PATH, HOLDOUT_SEED

TYPE_MAP: dict[str, int] = {"L": 0, "M": 1, "H": 2}
BASE_FEATURE_COLS: list[str] = [
    "type_encoded",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
PHYSICS_FEATURE_COLS: list[str] = [
    "temp_delta_k",
    "mechanical_power_w",
    "torque_wear_product",
]
FEATURE_COLS: list[str] = BASE_FEATURE_COLS + PHYSICS_FEATURE_COLS


def load_prepared_frame(csv_path: Path = CLEAN_DATASET_PATH) -> pd.DataFrame:
    """Читает очищенный датасет; сырой CSV очищает по правилам ETL."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Датасет {csv_path} не найден. Выполните "
            "`uv run python -m ml.download_data`, затем "
            "`uv run python -m etl.clean --from-raw-csv ml/data/ai4i2020.csv` "
            "(или передайте csv_path явно)."
        )

    df = pd.read_csv(csv_path)
    if "UDI" in df.columns:
        from etl.clean import clean_dataframe
        from etl.load_raw import COLUMN_RENAME_MAP

        df = clean_dataframe(df.rename(columns=COLUMN_RENAME_MAP))
    return df


def add_physics_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds deterministic physics-derived inputs used by benchmark models."""
    missing = [column for column in BASE_FEATURE_COLS if column not in frame.columns]
    if missing:
        raise ValueError(f"Не хватает исходных признаков для physics features: {missing}")

    enriched = frame[BASE_FEATURE_COLS].copy()
    enriched["temp_delta_k"] = (
        enriched["process_temperature_k"] - enriched["air_temperature_k"]
    )
    enriched["mechanical_power_w"] = (
        enriched["torque_nm"] * enriched["rotational_speed_rpm"] * 2.0 * np.pi / 60.0
    )
    enriched["torque_wear_product"] = enriched["torque_nm"] * enriched["tool_wear_min"]
    return enriched


def load_prepared_split(
    csv_path: Path = CLEAN_DATASET_PATH,
    random_state: int = HOLDOUT_SEED,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.DataFrame,
]:
    """Возвращает общий стратифицированный train/validation/test split 64/16/20."""
    df = load_prepared_frame(csv_path)
    df["type_encoded"] = df["type"].map(TYPE_MAP).astype(int)

    X = add_physics_features(df[BASE_FEATURE_COLS])
    y = df["machine_failure"].astype(int)
    y_array = y.to_numpy()

    indices = np.arange(len(df))
    idx_train_val, idx_test = train_test_split(
        indices, test_size=0.20, random_state=random_state, stratify=y_array
    )
    idx_train, idx_val = train_test_split(
        idx_train_val,
        test_size=0.20,
        random_state=random_state,
        stratify=y_array[idx_train_val],
    )

    test_meta = df.iloc[idx_test].copy()
    return (
        X.iloc[idx_train],
        X.iloc[idx_val],
        X.iloc[idx_test],
        y.iloc[idx_train],
        y.iloc[idx_val],
        y.iloc[idx_test],
        test_meta,
    )


def run_baselines(
    csv_path: Path = CLEAN_DATASET_PATH,
    output_path: Path = Path("ml/data/experiments_report.json"),
    n_splits: int = 5,
) -> list[dict[str, Any]]:
    """Compatibility entry point for the canonical seven-family CV screening."""
    from ml.experiments import run_all_experiments

    report = run_all_experiments(
        output_path=output_path,
        csv_path=csv_path,
        n_splits=n_splits,
    )
    return report["shortlist_results"]


if __name__ == "__main__":
    run_baselines()