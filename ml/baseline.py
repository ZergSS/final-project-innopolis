"""Baseline-модели для AI4I 2020 Predictive Maintenance.

Запуск:
    python -m ml.baseline
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ml.config import CLEAN_DATASET_PATH, HOLDOUT_SEED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml.baseline")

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


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """Метрики baseline-модели на тестовой выборке."""

    model_name: str
    threshold: float
    roc_auc: float
    pr_auc: float
    recall: float
    fpr: float
    precision: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int
    meets_br1_recall: bool
    meets_br2_fpr: bool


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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Делит данные 64/16/20 тем же seed, что и production holdout.

    Возвращает train (64%) и test (20%); validation (16%) оставлена production
    для выбора порога и не используется при обучении экспериментов.
    """
    df = load_prepared_frame(csv_path)
    df["type_encoded"] = df["type"].map(TYPE_MAP).astype(int)

    X = add_physics_features(df[BASE_FEATURE_COLS])
    y = df["machine_failure"].astype(int)
    y_array = y.to_numpy()

    indices = np.arange(len(df))
    idx_train_val, idx_test = train_test_split(
        indices, test_size=0.20, random_state=random_state, stratify=y_array
    )
    idx_train, _idx_val = train_test_split(
        idx_train_val,
        test_size=0.20,
        random_state=random_state,
        stratify=y_array[idx_train_val],
    )

    test_meta = df.iloc[idx_test].copy()
    return (
        X.iloc[idx_train],
        X.iloc[idx_test],
        y.iloc[idx_train],
        y.iloc[idx_test],
        test_meta,
    )


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> BaselineResult:
    """Вычисляет полный набор метрик классификации при заданном пороге."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    return BaselineResult(
        model_name=model_name,
        threshold=threshold,
        roc_auc=round(float(roc_auc_score(y_true, y_proba)), 4),
        pr_auc=round(float(average_precision_score(y_true, y_proba)), 4),
        recall=round(rec, 4),
        fpr=round(fpr, 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        meets_br1_recall=rec >= 0.85,
        meets_br2_fpr=fpr < 0.15,
    )


def run_baselines(
    csv_path: Path = CLEAN_DATASET_PATH,
    output_path: Path = Path("ml/data/baseline_metrics.json"),
) -> list[BaselineResult]:
    """Обучает LogisticRegression и DecisionTreeClassifier (порог 0.5) и сохраняет отчёт."""
    X_train, X_test, y_train, y_test, _ = load_prepared_split(csv_path=csv_path)

    models: dict[str, Any] = {
        "LogisticRegression (default)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(random_state=42, max_iter=1000)),
            ]
        ),
        "DecisionTree (default)": DecisionTreeClassifier(random_state=42),
    }

    results: list[BaselineResult] = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        res = evaluate_predictions(name, y_test.to_numpy(), proba, threshold=0.50)
        results.append(res)
        logger.info(
            "%s | ROC-AUC=%.4f | PR-AUC=%.4f | Recall=%.4f (BR-1: %s) | FPR=%.4f",
            res.model_name,
            res.roc_auc,
            res.pr_auc,
            res.recall,
            "OK" if res.meets_br1_recall else "FAIL",
            res.fpr,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    run_baselines()