"""Пайплайн обучения PyTorch MLP для AI4I 2020 Predictive Maintenance.

Запуск:
    python -m ml.train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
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
        BASELINE_METADATA_PATH,
        BASELINE_MODEL_PATH,
        BASELINE_MODEL_VERSION,
        BASELINE_TRANSFORMER_PATH,
        DATASET_MANIFEST_PATH,
        DATASET_PATH,
        DEFAULT_WARNING_RATIO,
        HOLDOUT_SEED,
        MODELS_DIR,
        RANDOM_SEED,
    )
except ImportError:
    RANDOM_SEED = 42
    HOLDOUT_SEED = RANDOM_SEED
    BASELINE_MODEL_VERSION = "baseline"
    DEFAULT_WARNING_RATIO = 0.5
    CLEAN_DATASET_PATH = Path("data/processed/clean.csv")
    DATASET_PATH = CLEAN_DATASET_PATH
    DATASET_MANIFEST_PATH = Path("ml/data/dataset_manifest.json")
    MODELS_DIR = Path("ml/models")
    BASELINE_MODEL_PATH = MODELS_DIR / "baseline_mlp.pt"
    BASELINE_TRANSFORMER_PATH = MODELS_DIR / "baseline_transformer.joblib"
    BASELINE_METADATA_PATH = MODELS_DIR / "baseline_metadata.json"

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
CV_FOLDS = 5
# Требования задания (docs/01_requirements.md, BR-1 и BR-2).
BR1_MIN_RECALL = 0.85
BR2_MAX_FPR = 0.15
# Бюджет FPR при выборе порога на validation — ровно BR-2 (FPR < 0.15).
THRESHOLD_SELECTION_MAX_FPR = BR2_MAX_FPR
# Gate допуска модели: средний Recall и нижняя граница по фолдам на 25 фолдах.
GATE_MIN_MEAN_RECALL = 0.85
GATE_MIN_FOLD_RECALL = 0.80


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


def fit_model_with_validation(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
) -> tuple[nn.Module, Any, np.ndarray, float, int]:
    """Обучает модель на train, выбирает лучший epoch только по val."""
    seed_everything(seed)
    y_train = df_train["machine_failure"].to_numpy(dtype=np.int64)
    y_val = df_val["machine_failure"].to_numpy(dtype=np.int64)

    transformer = (
        FeatureTransformer()
        if FeatureTransformer is not None
        else DefaultFeatureTransformer()
    )
    X_train = np.asarray(transformer.fit_transform(df_train), dtype=np.float32)
    X_val = np.asarray(transformer.transform(df_val), dtype=np.float32)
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
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "Early stopping на эпохе %d (best val_loss=%.4f)",
                    epoch,
                    best_val_loss,
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_proba = predict_probabilities(model, X_val, device)
    return model, transformer, val_proba, pos_weight_value, input_dim


def train_pipeline(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = BASELINE_MODEL_PATH,
    transformer_path: Path = BASELINE_TRANSFORMER_PATH,
    metadata_path: Path = BASELINE_METADATA_PATH,
    plots_dir: Path = MODELS_DIR / "eval_plots",
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    fixed_business_threshold: float | None = None,
    threshold_max_fpr: float = THRESHOLD_SELECTION_MAX_FPR,
    seed: int = HOLDOUT_SEED,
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

    y_val = y[idx_val]
    y_test = y[idx_test]

    model, transformer, val_proba, pos_weight_value, input_dim = fit_model_with_validation(
        df_train=df_train,
        df_val=df_val,
        device=device,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
    )
    X_test = np.asarray(transformer.transform(df_test), dtype=np.float32)

    # Выбор порога по бизнес-критерию на валидационной выборке.
    # Бюджет FPR — BR-2 (< 0.15). Тест не используется.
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
            f"FPR < {threshold_max_fpr} (BR-2), val recall="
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
        bootstrap_seed=seed,
        model_name="MLP (baseline)",
    )
    latency_ms = measure_single_inference_ms(model, X_test, device)

    # Сохранение версионированных артефактов
    model_path.parent.mkdir(parents=True, exist_ok=True)
    transformer_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_manifest_fields: dict[str, Any] = {}
    if dataset_path.resolve() == DATASET_PATH.resolve():
        dataset_manifest = json.loads(
            DATASET_MANIFEST_PATH.read_text(encoding="utf-8")
        )
        dataset_manifest_fields = {
            "dataset_manifest_sha256": dataset_manifest["canonical_sha256"],
            "source_dataset_rows": dataset_manifest["rows"],
        }

    torch.save(model.state_dict(), model_path)
    joblib.dump(transformer, transformer_path)

    metadata: dict[str, Any] = {
        "model_version": BASELINE_MODEL_VERSION,
        "architecture": model.__class__.__name__,
        "input_dim": input_dim,
        "features": FEATURE_COLUMNS,
        "dataset_path": str(dataset_path),
        "dataset_rows": dataset_rows,
        **dataset_manifest_fields,
        "trained_at": datetime.now(UTC).isoformat(),
        "random_seed": seed,
        "pos_weight": round(pos_weight_value, 4),
        "threshold": final_threshold,
        "warning_ratio": DEFAULT_WARNING_RATIO,
        "threshold_rationale": threshold_rationale,
        "val_searched_threshold": searched_threshold,
        "val_threshold_metrics": val_threshold_metrics,
        "test_metrics": eval_report["metrics"],
        "test_confidence_intervals": eval_report["confidence_intervals"],
        "br1_recall_established": None,
        "inference_latency_ms": latency_ms,
        "checkpoint_shippable": False,
        "meets_all_business_requirements": False,
        "acceptance_gate": {
            "status": "pending_cross_validation",
            "mean_recall_min": GATE_MIN_MEAN_RECALL,
            "fold_recall_min": GATE_MIN_FOLD_RECALL,
            "fold_fpr_max_exclusive": BR2_MAX_FPR,
        },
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


def _dataset_fingerprint(df: pd.DataFrame, dataset_path: Path) -> str:
    source_manifest_hash = None
    if dataset_path.resolve() == DATASET_PATH.resolve():
        manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
        source_manifest_hash = manifest["canonical_sha256"]
    processed_hash = hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()
    payload = json.dumps(
        {
            "source_manifest_sha256": source_manifest_hash,
            "processed_sha256": processed_hash,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stratified_cv_splits(
    labels: np.ndarray, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def fold_meets_br_criteria(recall: float, fpr: float) -> bool:
    """BR-1 и BR-2 на одном фолде: Recall >= 0.85 при FPR < 0.15."""
    return recall >= BR1_MIN_RECALL and fpr < BR2_MAX_FPR


def _run_cross_validation_seed(
    df: pd.DataFrame,
    dataset_fingerprint: str,
    seed: int,
    metrics_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    threshold_max_fpr: float,
) -> dict[str, Any]:
    labels = df["machine_failure"].to_numpy(dtype=np.int64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_results: list[dict[str, Any]] = []

    for fold_index, (train_val_idx, test_idx) in enumerate(
        stratified_cv_splits(labels, seed)
    ):
        fold_seed = seed * CV_FOLDS + fold_index
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.20,
            random_state=fold_seed,
            stratify=labels[train_val_idx],
        )
        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_val = df.iloc[val_idx].reset_index(drop=True)
        df_test = df.iloc[test_idx].reset_index(drop=True)
        y_val = labels[val_idx]
        y_test = labels[test_idx]

        model, transformer, val_proba, _, _ = fit_model_with_validation(
            df_train=df_train,
            df_val=df_val,
            device=device,
            seed=fold_seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
        )
        searched_threshold, val_threshold_metrics = select_business_threshold(
            y_val,
            val_proba,
            min_recall=0.85,
            max_fpr=threshold_max_fpr,
            target_threshold=0.70,
        )
        X_test = np.asarray(transformer.transform(df_test), dtype=np.float32)
        test_proba = predict_probabilities(model, X_test, device)
        evaluation = evaluate_binary_classifier(
            y_true=y_test,
            y_proba=test_proba,
            threshold=searched_threshold,
            test_meta=df_test,
            output_dir=None,
            bootstrap_seed=fold_seed,
        )
        recall_ci_lower = float(evaluation["confidence_intervals"]["recall"]["lower"])
        fpr = evaluation["metrics"]["fp"] / (
            evaluation["metrics"]["fp"] + evaluation["metrics"]["tn"]
        )
        fold_results.append(
            {
                "fold": fold_index + 1,
                "fold_seed": fold_seed,
                "train_rows": len(df_train),
                "validation_rows": len(df_val),
                "test_rows": len(df_test),
                "threshold": searched_threshold,
                "val_threshold_metrics": val_threshold_metrics,
                "metrics": evaluation["metrics"],
                "confidence_intervals": evaluation["confidence_intervals"],
                "recall_ci_lower": recall_ci_lower,
                "br_compliant": fold_meets_br_criteria(
                    float(evaluation["metrics"]["recall"]), fpr
                ),
            }
        )
        logger.info(
            "CV seed=%d fold=%d | PR-AUC=%.4f recall=%.4f FPR=%.4f",
            seed,
            fold_index + 1,
            evaluation["metrics"]["pr_auc"],
            evaluation["metrics"]["recall"],
            fpr,
        )

    metric_summaries: dict[str, dict[str, float]] = {}
    for metric_name in ("pr_auc", "recall", "fpr"):
        values = np.asarray(
            [fold["metrics"][metric_name] for fold in fold_results],
            dtype=np.float64,
        )
        metric_summaries[metric_name] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values)), 4),
        }
    metric_summaries["recall"]["min"] = min(
        fold["metrics"]["recall"] for fold in fold_results
    )

    result: dict[str, Any] = {
        "seed": seed,
        "n_splits": CV_FOLDS,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_rows": len(df),
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "threshold_max_fpr": threshold_max_fpr,
        },
        "folds": fold_results,
        "summary": metric_summaries,
        "br_compliant_folds": sum(fold["br_compliant"] for fold in fold_results),
    }
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"metrics_seed{seed}.json"
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def _aggregate_cv_results(
    results: list[dict[str, Any]], dataset_fingerprint: str
) -> dict[str, Any]:
    if not results:
        raise ValueError("Для агрегации не найдено ни одного результата 5-fold CV.")

    metrics: dict[str, dict[str, float]] = {}
    for metric_name in ("pr_auc", "recall", "fpr"):
        means = np.asarray(
            [result["summary"][metric_name]["mean"] for result in results],
            dtype=np.float64,
        )
        metrics[metric_name] = {
            "mean": round(float(np.mean(means)), 4),
            "std": round(float(np.std(means)), 4),
        }
    metrics["recall"]["min"] = min(
        result["summary"]["recall"]["min"] for result in results
    )

    all_folds = [fold for result in results for fold in result["folds"]]
    recalls = np.asarray([fold["metrics"]["recall"] for fold in all_folds], dtype=np.float64)
    fprs = np.asarray([fold["metrics"]["fpr"] for fold in all_folds], dtype=np.float64)
    observed = {
        "mean_recall": round(float(np.mean(recalls)), 4),
        "min_fold_recall": round(float(np.min(recalls)), 4),
        "max_fold_fpr": round(float(np.max(fprs)), 4),
        "br_compliant_folds": sum(fold["br_compliant"] for fold in all_folds),
    }
    passed = (
        observed["mean_recall"] >= GATE_MIN_MEAN_RECALL
        and observed["min_fold_recall"] >= GATE_MIN_FOLD_RECALL
        and observed["max_fold_fpr"] < BR2_MAX_FPR
    )
    return {
        "dataset_fingerprint": dataset_fingerprint,
        "seed_results": sorted(result["seed"] for result in results),
        "repetitions": len(results),
        "folds_per_repetition": CV_FOLDS,
        "training_config": results[0]["training_config"],
        "metrics": metrics,
        "br_compliant_folds": observed["br_compliant_folds"],
        "acceptance_gate": {
            "rule": (
                "средний Recall по всем фолдам >= 0.85; Recall каждого фолда >= 0.80; "
                "FPR каждого фолда < 0.15 (BR-1, BR-2)"
            ),
            "criteria": {
                "mean_recall_min": GATE_MIN_MEAN_RECALL,
                "fold_recall_min": GATE_MIN_FOLD_RECALL,
                "fold_fpr_max_exclusive": BR2_MAX_FPR,
            },
            "observed": observed,
            "passed": passed,
        },
    }


def run_training_suite(
    seed: int = 0,
    splits: int = 5,
    dataset_path: Path = DATASET_PATH,
    metrics_dir: Path = MODELS_DIR,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    threshold_max_fpr: float = THRESHOLD_SELECTION_MAX_FPR,
) -> dict[str, Any]:
    """Запускает повторный 5-fold CV и публикует модель с фиксированным holdout."""
    if seed < 0:
        raise ValueError("seed должен быть неотрицательным.")
    if splits < 1:
        raise ValueError("splits должен быть не меньше 1.")

    df = load_training_dataset(dataset_path)
    fingerprint = _dataset_fingerprint(df, dataset_path)
    training_config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "threshold_max_fpr": threshold_max_fpr,
    }
    for current_seed in range(seed, seed + splits):
        _run_cross_validation_seed(
            df=df,
            dataset_fingerprint=fingerprint,
            seed=current_seed,
            metrics_dir=metrics_dir,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            threshold_max_fpr=threshold_max_fpr,
        )

    matching_results: list[dict[str, Any]] = []
    for metrics_path in sorted(metrics_dir.glob("metrics_seed*.json")):
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (
            result.get("n_splits") == CV_FOLDS
            and result.get("dataset_fingerprint") == fingerprint
            and result.get("training_config") == training_config
        ):
            matching_results.append(result)
    cv_summary = _aggregate_cv_results(matching_results, fingerprint)

    holdout_metadata = train_pipeline(
        dataset_path=dataset_path,
        seed=HOLDOUT_SEED,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        threshold_max_fpr=threshold_max_fpr,
    )
    checkpoint_shippable = cv_summary["acceptance_gate"]["passed"]
    holdout_br = (
        float(holdout_metadata["test_metrics"]["recall"]) >= BR1_MIN_RECALL
        and float(holdout_metadata["test_metrics"]["fpr"]) < BR2_MAX_FPR
    )
    holdout_metadata["cross_validation"] = cv_summary
    holdout_metadata["br1_recall_established"] = holdout_br
    holdout_metadata["checkpoint_shippable"] = checkpoint_shippable
    holdout_metadata["acceptance_gate"] = cv_summary["acceptance_gate"]
    holdout_metadata["meets_all_business_requirements"] = bool(
        holdout_br and holdout_metadata["inference_latency_ms"] < 50.0
    )
    BASELINE_METADATA_PATH.write_text(
        json.dumps(holdout_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return holdout_metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Обучение модели и оценка воспроизводимости.")
    parser.add_argument("--seed", type=int, default=0, help="Начальный seed CV-прогонов.")
    parser.add_argument(
        "--splits",
        type=int,
        default=5,
        help="Количество независимых 5-fold CV-прогонов, начиная с --seed.",
    )
    args = parser.parse_args(argv)
    run_training_suite(seed=args.seed, splits=args.splits)


if __name__ == "__main__":
    main()