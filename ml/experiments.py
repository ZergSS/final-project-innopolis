"""Оценка качества модели, построение графиков ROC/PR/CM и анализ ошибок.

Использование:
    from ml.evaluate import evaluate_binary_classifier, analyze_prediction_errors
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Неинтерактивный backend для работы в Docker, CI и Airflow без X11
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger("ml.evaluate")


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    """Полный набор метрик бинарной классификации при выбранном пороге."""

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

    def to_dict(self) -> dict[str, Any]:
        """Преобразует метрики в сериализуемый словарь."""
        return asdict(self)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.70,
) -> EvaluationMetrics:
    """Рассчитывает метрики качества и confusion matrix для заданного порога."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
    prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

    return EvaluationMetrics(
        threshold=round(float(threshold), 4),
        roc_auc=round(float(roc_auc_score(y_true_arr, y_proba_arr)), 4),
        pr_auc=round(float(average_precision_score(y_true_arr, y_proba_arr)), 4),
        recall=round(rec, 4),
        fpr=round(fpr, 4),
        precision=round(prec, 4),
        f1=round(f1, 4),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        meets_br1_recall=bool(rec >= 0.85),
        meets_br2_fpr=bool(fpr < 0.15),
    )


def save_evaluation_plots(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    output_dir: Path = Path("ml/data"),
) -> dict[str, str]:
    """Строит и сохраняет графики ROC-кривой, PR-кривой и матрицы ошибок."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= threshold).astype(int)

    metrics = compute_classification_metrics(y_true_arr, y_proba_arr, threshold=threshold)

    # 1. ROC-кривая с отметкой рабочей точки (threshold)
    fpr_curve, tpr_curve, _ = roc_curve(y_true_arr, y_proba_arr)
    roc_path = output_dir / "roc_curve.png"
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(fpr_curve, tpr_curve, color="#1f77b4", lw=2, label=f"MLP (ROC-AUC = {metrics.roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Случайный классификатор")
    ax.axvline(0.15, color="#d62728", linestyle=":", lw=1.2, label="Лимит BR-2 (FPR = 0.15)")
    ax.axhline(0.85, color="#2ca02c", linestyle=":", lw=1.2, label="Цель BR-1 (Recall = 0.85)")
    ax.scatter(
        [metrics.fpr],
        [metrics.recall],
        color="#ff7f0e",
        s=70,
        zorder=5,
        label=f"Порог {threshold:.2f} (Recall={metrics.recall:.3f}, FPR={metrics.fpr:.3f})",
    )
    ax.set_title("ROC-кривая — AI4I Predictive Maintenance")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(roc_path)
    plt.close(fig)

    # 2. Precision-Recall кривая
    prec_curve, rec_curve, _ = precision_recall_curve(y_true_arr, y_proba_arr)
    pr_path = output_dir / "pr_curve.png"
    baseline_rate = float(np.mean(y_true_arr))
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(rec_curve, prec_curve, color="#9467bd", lw=2, label=f"MLP (PR-AUC = {metrics.pr_auc:.4f})")
    ax.axhline(baseline_rate, color="gray", linestyle="--", lw=1, label=f"Базовая доля отказов ({baseline_rate:.3f})")
    ax.scatter(
        [metrics.recall],
        [metrics.precision],
        color="#ff7f0e",
        s=70,
        zorder=5,
        label=f"Порог {threshold:.2f} (Recall={metrics.recall:.3f}, Prec={metrics.precision:.3f})",
    )
    ax.set_title("Precision-Recall кривая — AI4I Predictive Maintenance")
    ax.set_xlabel("Recall (Полнота)")
    ax.set_ylabel("Precision (Точность)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(pr_path)
    plt.close(fig)

    # 3. Confusion Matrix
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    cm_path = output_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    classes = ["Норма (0)", "Отказ (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        title=f"Матрица ошибок (порог = {threshold:.2f})",
        ylabel="Истинный класс",
        xlabel="Прогноз модели",
    )
    thresh_color = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh_color else "black",
                fontsize=12,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)

    logger.info("Графики оценки сохранены в %s", output_dir)
    return {
        "roc_curve": str(roc_path),
        "pr_curve": str(pr_path),
        "confusion_matrix": str(cm_path),
    }


def analyze_prediction_errors(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.70,
) -> dict[str, Any]:
    """Выполняет детальный анализ ошибок (FN и FP) по подтипам отказов и классам станков."""
    df_err = test_meta.copy().reset_index(drop=True)
    df_err["y_true"] = np.asarray(y_true, dtype=int)
    df_err["y_proba"] = np.round(np.asarray(y_proba, dtype=float), 4)
    df_err["y_pred"] = (df_err["y_proba"] >= threshold).astype(int)

    fn_df = df_err[(df_err["y_true"] == 1) & (df_err["y_pred"] == 0)]
    fp_df = df_err[(df_err["y_true"] == 0) & (df_err["y_pred"] == 1)]

    # Разбивка пропущенных отказов (FN) по физическим механизмам AI4I (TWF/HDF/PWF/OSF/RNF)
    col_aliases = {
        "twf": ["twf", "TWF"],
        "hdf": ["hdf", "HDF"],
        "pwf": ["pwf", "PWF"],
        "osf": ["osf", "OSF"],
        "rnf": ["rnf", "RNF"],
    }
    fn_by_mode: dict[str, dict[str, Any]] = {}
    for canonical, candidates in col_aliases.items():
        actual_col = next((c for c in candidates if c in df_err.columns), None)
        if actual_col is not None:
            total_mode = int(df_err[actual_col].sum())
            missed_mode = int(fn_df[actual_col].sum())
            fn_by_mode[canonical.upper()] = {
                "total_in_test": total_mode,
                "missed_fn": missed_mode,
                "recall_by_mode": round(1.0 - (missed_mode / total_mode), 4) if total_mode > 0 else None,
            }

    type_col = "type" if "type" in df_err.columns else ("Type" if "Type" in df_err.columns else None)
    fp_by_type = fp_df[type_col].value_counts().to_dict() if type_col else {}

    hard_fn_cols = [
        c
        for c in [
            "UDI",
            "udi",
            "type",
            "Type",
            "air_temperature_k",
            "Air temperature [K]",
            "process_temperature_k",
            "Process temperature [K]",
            "rotational_speed_rpm",
            "Rotational speed [rpm]",
            "torque_nm",
            "Torque [Nm]",
            "tool_wear_min",
            "Tool wear [min]",
            "y_proba",
        ]
        if c in fn_df.columns
    ]

    return {
        "threshold": round(float(threshold), 4),
        "false_negatives_count": int(len(fn_df)),
        "false_positives_count": int(len(fp_df)),
        "fn_breakdown_by_failure_mode": fn_by_mode,
        "fp_breakdown_by_machine_type": fp_by_type,
        "hardest_missed_cases": fn_df.sort_values("y_proba").head(5)[hard_fn_cols].to_dict(orient="records"),
    }


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.70,
    test_meta: pd.DataFrame | None = None,
    output_dir: Path = Path("ml/data"),
) -> dict[str, Any]:
    """Комплексная оценка модели: метрики, графики и (опционально) разбор ошибок."""
    metrics = compute_classification_metrics(y_true, y_proba, threshold=threshold)
    plots = save_evaluation_plots(y_true, y_proba, threshold=threshold, output_dir=output_dir)

    result: dict[str, Any] = {
        "metrics": metrics.to_dict(),
        "plots": plots,
    }
    if test_meta is not None:
        result["error_analysis"] = analyze_prediction_errors(
            test_meta=test_meta,
            y_true=y_true,
            y_proba=y_proba,
            threshold=threshold,
        )
    return result