"""Оценка качества модели, построение графиков ROC/PR/CM и анализ ошибок"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
        return asdict(self)

def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.70,
) -> EvaluationMetrics:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
    prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

    return EvaluationMetrics(
        # Порог хранится без округления: при рабочем пороге ~2.6e-05 округление
        # до 4 знаков записывает в метрики 0.0 и расходится с gate и serving.
        threshold=float(threshold),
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

def wilson_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Доверительный интервал Уилсона для доли (устойчив при малых ``total``).

    Recall на тесте считается по десяткам положительных примеров, поэтому
    точечная оценка без интервала не позволяет сказать, выполнено ли требование
    BR-1 (recall >= 0.85) или это совпадение.
    """
    if total <= 0:
        return {"estimate": float("nan"), "lower": float("nan"), "upper": float("nan")}
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half_width = z * (p * (1.0 - p) / total + z * z / (4.0 * total * total)) ** 0.5 / denominator
    return {
        "estimate": round(float(p), 4),
        "lower": round(float(max(0.0, center - half_width)), 4),
        "upper": round(float(min(1.0, center + half_width)), 4),
    }

def bootstrap_auc_intervals(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Перцентильный bootstrap-интервал для ROC-AUC и PR-AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    rng = np.random.default_rng(seed)
    n_obs = len(y_true_arr)
    roc_scores: list[float] = []
    pr_scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_obs, n_obs)
        sample_true = y_true_arr[idx]
        if sample_true.min() == sample_true.max():
            continue
        roc_scores.append(float(roc_auc_score(sample_true, y_proba_arr[idx])))
        pr_scores.append(float(average_precision_score(sample_true, y_proba_arr[idx])))

    alpha = (1.0 - confidence) / 2.0
    result: dict[str, dict[str, float]] = {}
    for name, values, point in (
        ("roc_auc", roc_scores, float(roc_auc_score(y_true_arr, y_proba_arr))),
        ("pr_auc", pr_scores, float(average_precision_score(y_true_arr, y_proba_arr))),
    ):
        if not values:
            continue
        result[name] = {
            "estimate": round(point, 4),
            "lower": round(float(np.quantile(values, alpha)), 4),
            "upper": round(float(np.quantile(values, 1.0 - alpha)), 4),
        }
    return result

def metric_confidence_intervals(
    metrics: EvaluationMetrics,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Собирает интервалы для всех метрик, на которые опираются требования BR-1/BR-2."""
    positives = metrics.tp + metrics.fn
    negatives = metrics.tn + metrics.fp
    auc_intervals = bootstrap_auc_intervals(
        y_true,
        y_proba,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=bootstrap_seed,
    )
    return {
        "confidence_level": confidence,
        "recall": {**wilson_interval(metrics.tp, positives, confidence), "method": "wilson"},
        "fpr": {**wilson_interval(metrics.fp, negatives, confidence), "method": "wilson"},
        "precision": {
            **wilson_interval(metrics.tp, metrics.tp + metrics.fp, confidence),
            "method": "wilson",
        },
        "roc_auc": {**auc_intervals.get("roc_auc", {}), "method": "bootstrap"},
        "pr_auc": {**auc_intervals.get("pr_auc", {}), "method": "bootstrap"},
        "test_positives": positives,
        "test_negatives": negatives,
    }

def format_threshold(value: float) -> str:
    """Порог вероятности в читаемом виде: научная запись для значений у нуля."""
    if 0 < value < 1e-3:
        return f"{value:.2e}"
    return f"{value:.2f}"


def save_evaluation_plots(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    output_dir: Path = Path("ml/data"),
    model_name: str = "HistGradientBoosting",
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= threshold).astype(int)
    metrics = compute_classification_metrics(y_true_arr, y_proba_arr, threshold=threshold)

    fpr_curve, tpr_curve, _ = roc_curve(y_true_arr, y_proba_arr)
    roc_path = output_dir / "roc_curve.png"
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(fpr_curve, tpr_curve, color="#1f77b4", lw=2, label=f"{model_name} (ROC-AUC = {metrics.roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Случайный классификатор")
    ax.axvline(0.15, color="#d62728", linestyle=":", lw=1.2, label="Лимит BR-2 (FPR = 0.15)")
    ax.axhline(0.85, color="#2ca02c", linestyle=":", lw=1.2, label="Цель BR-1 (Recall = 0.85)")
    ax.scatter([metrics.fpr], [metrics.recall], color="#ff7f0e", s=70, zorder=5,
               label=f"Порог {format_threshold(threshold)} (Recall={metrics.recall:.3f}, FPR={metrics.fpr:.3f})")
    ax.set_title("ROC-кривая — AI4I Predictive Maintenance")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(roc_path)
    plt.close(fig)

    prec_curve, rec_curve, _ = precision_recall_curve(y_true_arr, y_proba_arr)
    pr_path = output_dir / "pr_curve.png"
    baseline_rate = float(np.mean(y_true_arr))
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.plot(rec_curve, prec_curve, color="#9467bd", lw=2, label=f"{model_name} (PR-AUC = {metrics.pr_auc:.4f})")
    ax.axhline(baseline_rate, color="gray", linestyle="--", lw=1, label=f"Базовая доля отказов ({baseline_rate:.3f})")
    ax.scatter([metrics.recall], [metrics.precision], color="#ff7f0e", s=70, zorder=5,
               label=f"Порог {format_threshold(threshold)} (Recall={metrics.recall:.3f}, Prec={metrics.precision:.3f})")
    ax.set_title("Precision-Recall кривая — AI4I Predictive Maintenance")
    ax.set_xlabel("Recall (Полнота)")
    ax.set_ylabel("Precision (Точность)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(pr_path)
    plt.close(fig)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    cm_path = output_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    classes = ["Норма (0)", "Отказ (1)"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=classes, yticklabels=classes,
           title=f"Матрица ошибок (порог = {format_threshold(threshold)})", ylabel="Истинный класс", xlabel="Прогноз модели")
    thresh_color = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh_color else "black", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)

    return {"roc_curve": str(roc_path), "pr_curve": str(pr_path), "confusion_matrix": str(cm_path)}

def analyze_prediction_errors(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.70,
) -> dict[str, Any]:
    df_err = test_meta.copy().reset_index(drop=True)
    proba = np.asarray(y_proba, dtype=float)
    df_err["y_true"] = np.asarray(y_true, dtype=int)
    # Порог сравнивается с неокруглённой вероятностью: при малых порогах (финалист
    # HGB, threshold ~2.6e-05) округление до 4 знаков обнуляет часть предсказаний.
    df_err["y_proba"] = np.round(proba, 6)
    df_err["y_pred"] = (proba >= threshold).astype(int)

    fn_df = df_err[(df_err["y_true"] == 1) & (df_err["y_pred"] == 0)]
    fp_df = df_err[(df_err["y_true"] == 0) & (df_err["y_pred"] == 1)]

    col_aliases = {"twf": ["twf", "TWF"], "hdf": ["hdf", "HDF"], "pwf": ["pwf", "PWF"], "osf": ["osf", "OSF"], "rnf": ["rnf", "RNF"]}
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
        c for c in [
            "UDI", "udi", "type", "Type", "air_temperature_k", "Air temperature [K]",
            "process_temperature_k", "Process temperature [K]", "rotational_speed_rpm",
            "Rotational speed [rpm]", "torque_nm", "Torque [Nm]", "tool_wear_min",
            "Tool wear [min]", "y_proba",
        ] if c in fn_df.columns
    ]

    return {
        "threshold": float(threshold),
        "false_negatives_count": len(fn_df),
        "false_positives_count": len(fp_df),
        "fn_breakdown_by_failure_mode": fn_by_mode,
        "fp_breakdown_by_machine_type": fp_by_type,
        "hardest_missed_cases": fn_df.sort_values("y_proba").head(5)[hard_fn_cols].to_dict(orient="records"),
    }

def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.70,
    test_meta: pd.DataFrame | None = None,
    output_dir: Path | None = Path("ml/data"),
    bootstrap_seed: int = 42,
    model_name: str = "HistGradientBoosting",
) -> dict[str, Any]:
    metrics = compute_classification_metrics(y_true, y_proba, threshold=threshold)
    plots = (
        save_evaluation_plots(
            y_true,
            y_proba,
            threshold=threshold,
            output_dir=output_dir,
            model_name=model_name,
        )
        if output_dir is not None
        else {}
    )
    result: dict[str, Any] = {
        "metrics": metrics.to_dict(),
        "confidence_intervals": metric_confidence_intervals(
            metrics,
            y_true=np.asarray(y_true),
            y_proba=np.asarray(y_proba),
            bootstrap_seed=bootstrap_seed,
        ),
        "plots": plots,
    }
    if test_meta is not None:
        result["error_analysis"] = analyze_prediction_errors(
            test_meta=test_meta, y_true=y_true, y_proba=y_proba, threshold=threshold
        )
    return result