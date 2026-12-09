"""Пайплайн обучения PyTorch MLP для AI4I 2020 Predictive Maintenance.

Запуск:
    python -m ml.train
"""
from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ml.evaluate import evaluate_binary_classifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml.train")

# Импорт проектных модулей с сохранением совместимости контрактов репозитория
try:
    from ml.config import (
        DATASET_PATH,
        DEFAULT_WARNING_RATIO,
        METADATA_PATH,
        MODEL_PATH,
        MODEL_VERSION,
        RANDOM_SEED,
        TRANSFORMER_PATH,
        MODELS_DIR,
    )
except ImportError:
    RANDOM_SEED = 42
    MODEL_VERSION = "v1"
    DEFAULT_WARNING_RATIO = 0.5
    CLEAN_DATASET_PATH = Path("data/processed/clean.csv")
    DATASET_PATH = CLEAN_DATASET_PATH
    MODELS_DIR = Path("ml/models")
    MODEL_PATH = MODELS_DIR / "model_v1.pt"
    TRANSFORMER_PATH = MODELS_DIR / "transformer_v1.joblib"
    METADATA_PATH = MODELS_DIR / "metadata_v1.json"

try:
    from ml.features import FeatureTransformer
except ImportError:
    FeatureTransformer = None  # type: ignore[assignment, misc]

try:
    from ml.model import BinaryClassifier
except ImportError:
    BinaryClassifier = None  # type: ignore[assignment, misc]


TYPE_ORDINAL_MAP: dict[str, int] = {"L": 0, "M": 1, "H": 2}
RAW_TO_SNAKE: dict[str, str] = {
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
FEATURE_COLUMNS: list[str] = [
    "type_ordinal",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]


def load_training_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Загружает очищенный ETL-датасет; обучение на raw CSV не используется."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Очищенный датасет не найден: {dataset_path}. "
            "Сначала запустите `uv run python -m etl.clean`."
        )

    source_df = pd.read_csv(dataset_path)
    if source_df.empty:
        raise ValueError(f"Очищенный датасет пуст: {dataset_path}")
    return source_df.rename(columns=RAW_TO_SNAKE).copy()


class DefaultFeatureTransformer:
    """Резервный препроцессор (Ordinal Type + StandardScaler), если ml.features недоступен."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.feature_names_ = FEATURE_COLUMNS

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        frame = df.rename(columns=RAW_TO_SNAKE).copy()
        if "type_ordinal" not in frame.columns:
            frame["type_ordinal"] = frame["type"].map(TYPE_ORDINAL_MAP).astype(float)
        return frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    def fit(self, df: pd.DataFrame) -> DefaultFeatureTransformer:
        X = self._encode(df)
        self.scaler.fit(X)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._encode(df)
        return self.scaler.transform(X).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


class DefaultBinaryClassifier(nn.Module):
    """MLP-классификатор, возвращающий сырые логиты (под BCEWithLogitsLoss)."""

    def __init__(self, input_dim: int = 6, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_features, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_features = h_dim
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def seed_everything(seed: int = 42) -> None:
    """Фиксирует все генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_business_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    min_recall: float = 0.85,
    max_fpr: float = 0.15,
    target_threshold: float = 0.70,
) -> tuple[float, dict[str, float]]:
    """Подбирает порог классификации строго по бизнес-требованиям BR-1 и BR-2.

    Правило аттестации: порог выбирается не по F1/Accuracy, а как максимальный
    Recall при выполнении ограничения FPR < 0.15.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)

    best_threshold = target_threshold
    best_recall = -1.0
    best_summary: dict[str, float] = {}

    for thr in np.linspace(0.05, 0.95, 181):
        y_pred = (y_proba_arr >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        if fpr < max_fpr and rec > best_recall:
            best_recall = rec
            best_threshold = float(round(thr, 4))
            best_summary = {
                "threshold": best_threshold,
                "recall": round(rec, 4),
                "fpr": round(fpr, 4),
                "precision": round(prec, 4),
                "f1": round(f1, 4),
                "meets_br1": float(rec >= min_recall),
            }

    return best_threshold, best_summary


@torch.no_grad()
def predict_probabilities(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    """Вычисляет вероятности отказа P(y=1|x) через сигмоиду от логитов."""
    model.eval()
    tensor_x = torch.tensor(X, dtype=torch.float32, device=device)
    logits = model(tensor_x)
    if logits.ndim > 1:
        logits = logits.squeeze(-1)
    probs = torch.sigmoid(logits).cpu().numpy()
    return probs


def measure_single_inference_ms(model: nn.Module, sample_x: np.ndarray, device: torch.device, n_runs: int = 200) -> float:
    """Измеряет среднее время одиночного инференса в миллисекундах (BR-3 < 50 мс)."""
    model.eval()
    x_one = torch.tensor(sample_x[:1], dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(10):  # прогрев
            _ = torch.sigmoid(model(x_one))
        start = time.perf_counter()
        for _ in range(n_runs):
            _ = torch.sigmoid(model(x_one))
        elapsed_ms = ((time.perf_counter() - start) / n_runs) * 1000.0
    return round(float(elapsed_ms), 4)


def train_pipeline(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    transformer_path: Path = TRANSFORMER_PATH,
    metadata_path: Path = METADATA_PATH,
    plots_dir: Path = MODELS_DIR / "eval_plots",
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    fixed_business_threshold: float | None = None,
    threshold_max_fpr: float = 0.10,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Полный цикл обучения, калибровки бизнес-порога, оценки и сохранения артефактов."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_training_dataset(dataset_path)
    dataset_rows = len(df)
    y = df["machine_failure"].to_numpy(dtype=np.int64)

    # Стратифицированное разбиение: 64% train / 16% val / 20% test
    idx_all = np.arange(len(df))
    idx_train_val, idx_test = train_test_split(
        idx_all, test_size=0.20, random_state=seed, stratify=y
    )
    idx_train, idx_val = train_test_split(
        idx_train_val, test_size=0.20, random_state=seed, stratify=y[idx_train_val]
    )

    df_train = df.iloc[idx_train].reset_index(drop=True)
    df_val = df.iloc[idx_val].reset_index(drop=True)
    df_test = df.iloc[idx_test].reset_index(drop=True)

    y_train = y[idx_train]
    y_val = y[idx_val]
    y_test = y[idx_test]

    # Анти-leakage: препроцессор обучается ИСКЛЮЧИТЕЛЬНО на df_train
    transformer = FeatureTransformer() if FeatureTransformer is not None else DefaultFeatureTransformer()
    X_train = np.asarray(transformer.fit_transform(df_train), dtype=np.float32)
    X_val = np.asarray(transformer.transform(df_val), dtype=np.float32)
    X_test = np.asarray(transformer.transform(df_test), dtype=np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
    )

    input_dim = X_train.shape[1]
    model: nn.Module = (
        BinaryClassifier(input_dim=input_dim)
        if BinaryClassifier is not None
        else DefaultBinaryClassifier(input_dim=input_dim)
    ).to(device)

    # Компенсация дисбаланса классов (3.39% отказов) через pos_weight = N_neg / N_pos
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    pos_weight_value = float(n_neg / max(n_pos, 1))
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            if logits.ndim > 1:
                logits = logits.squeeze(-1)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        # Валидация
        model.eval()
        with torch.no_grad():
            val_x_t = torch.tensor(X_val, dtype=torch.float32, device=device)
            val_y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
            val_logits = model(val_x_t)
            if val_logits.ndim > 1:
                val_logits = val_logits.squeeze(-1)
            val_loss = float(criterion(val_logits, val_y_t).item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping на эпохе %d (best val_loss=%.4f)", epoch, best_val_loss)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Выбор порога по бизнес-критерию на валидационной выборке (или фиксация значения).
    # Ограничение FPR на валидации берётся с запасом к лимиту BR-2 (0.15): выбор
    # порога ровно на границе при нескольких десятках положительных примеров
    # не переносится на тест.
    val_proba = predict_probabilities(model, X_val, device)
    searched_threshold, val_threshold_metrics = select_business_threshold(
        y_val, val_proba, min_recall=0.85, max_fpr=threshold_max_fpr, target_threshold=0.70
    )
    final_threshold = fixed_business_threshold if fixed_business_threshold is not None else searched_threshold
    threshold_rationale = (
        f"Порог зафиксирован значением {fixed_business_threshold}: найденный на валидации "
        f"{searched_threshold} дал FPR={val_threshold_metrics.get('fpr')}."
        if fixed_business_threshold is not None
        else (
            f"Порог {searched_threshold} выбран на валидации как максимальный recall при "
            f"FPR < {threshold_max_fpr} (запас к лимиту BR-2 = 0.15), val recall="
            f"{val_threshold_metrics.get('recall')}, val FPR={val_threshold_metrics.get('fpr')}. "
            "Тестовая выборка для выбора порога не использовалась."
        )
    )

    # Финальная оценка на отложенной тестовой выборке
    test_proba = predict_probabilities(model, X_test, device)
    eval_report = evaluate_binary_classifier(
        y_true=y_test,
        y_proba=test_proba,
        threshold=final_threshold,
        test_meta=df_test,
        output_dir=plots_dir,
    )
    latency_ms = measure_single_inference_ms(model, X_test, device)

    # Сохранение версионированных артефактов
    model_path.parent.mkdir(parents=True, exist_ok=True)
    transformer_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), model_path)
    joblib.dump(transformer, transformer_path)

    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "architecture": model.__class__.__name__,
        "input_dim": input_dim,
        "features": FEATURE_COLUMNS,
        "dataset_path": str(dataset_path),
        "dataset_rows": dataset_rows,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "pos_weight": round(pos_weight_value, 4),
        "threshold": final_threshold,
        "warning_ratio": DEFAULT_WARNING_RATIO,
        "threshold_rationale": threshold_rationale,
        "val_searched_threshold": searched_threshold,
        "val_threshold_metrics": val_threshold_metrics,
        "test_metrics": eval_report["metrics"],
        "test_confidence_intervals": eval_report["confidence_intervals"],
        "br1_recall_established": bool(
            eval_report["confidence_intervals"]["recall"]["lower"] >= 0.85
        ),
        "inference_latency_ms": latency_ms,
        "meets_all_business_requirements": bool(
            eval_report["metrics"]["meets_br1_recall"]
            and eval_report["metrics"]["meets_br2_fpr"]
            and latency_ms < 50.0
        ),
        "error_analysis": eval_report["error_analysis"],
        "artifacts": {
            "model_path": str(model_path),
            "transformer_path": str(transformer_path),
            "plots": eval_report["plots"],
        },
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "Обучение завершено | Порог=%.2f | Recall=%.4f | FPR=%.4f | PR-AUC=%.4f | Latency=%.3f мс",
        final_threshold,
        eval_report["metrics"]["recall"],
        eval_report["metrics"]["fpr"],
        eval_report["metrics"]["pr_auc"],
        latency_ms,
    )
    return metadata


if __name__ == "__main__":
    train_pipeline()