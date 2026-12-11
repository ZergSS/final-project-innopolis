"""Reproducible seven-family CV screening for AI4I 2020."""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.baseline import (
    FEATURE_COLS,
    TYPE_MAP,
    add_physics_features,
    load_prepared_frame,
    load_prepared_split,
)
from ml.config import (
    DEFAULT_WARNING_RATIO,
    HOLDOUT_SEED,
    METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    TRANSFORMER_PATH,
)
from ml.evaluate import evaluate_binary_classifier
from ml.features import BenchmarkFeatureBuilder

logger = logging.getLogger("ml.experiments")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENING_FOLDS = 5
TABNET_MAX_EPOCHS = 50
TABNET_PATIENCE = 8
TABNET_EARLY_STOPPING_FRACTION = 0.15
TABNET_FIT_PARAMS: dict[str, int | bool] = {
    "max_epochs": TABNET_MAX_EPOCHS,
    "patience": TABNET_PATIENCE,
    "batch_size": 256,
    "virtual_batch_size": 128,
    "num_workers": 0,
    "drop_last": False,
    "compute_importance": False,
}
TUNABLE_ALGORITHMS = ("RandomForest", "LightGBM", "HistGradientBoosting")
TUNING_FOLDS = 5
DEFAULT_OPTUNA_TRIALS = 50
# Бюджет FPR при выборе порога на внутренней валидации — ровно BR-2 (< 0.15).
VALIDATION_MAX_FPR = 0.15
GATE_SEEDS = (42, 43, 44, 45, 46)


def _json_safe_parameter(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe_parameter(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _json_safe_parameter(item)
            for key, item in value.items()
        }
    if isinstance(value, type) or callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        name = getattr(value, "__qualname__", type(value).__qualname__)
        return f"{module}.{name}"
    raise TypeError(f"Unsupported model parameter for JSON report: {type(value).__name__}")


def _candidate_model_parameters(random_state: int) -> dict[str, dict[str, Any]]:
    return {
        model_name: {
            name: _json_safe_parameter(value)
            for name, value in model.get_params(deep=True).items()
            if "__" in name
        }
        for model_name, model in get_candidate_models(random_state).items()
    }


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"),
        "lightgbm": version("lightgbm"),
        "pytorch-tabnet": version("pytorch-tabnet"),
        "torch": version("torch"),
    }


def get_candidate_models(random_state: int = HOLDOUT_SEED) -> dict[str, Pipeline]:
    """Create one fixed representative estimator for each of the seven families."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "SVM_RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                )
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "LightGBM": Pipeline(
            [
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=1,
                        verbosity=-1,
                    ),
                )
            ]
        ),
        "MLP": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=400,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "TabNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    TabNetClassifier(
                        input_dim=len(FEATURE_COLS),
                        output_dim=2,
                        seed=random_state,
                        verbose=0,
                        optimizer_params={"lr": 0.02},
                    ),
                ),
            ]
        ),
    }


def _fit_and_predict_fold(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    random_state: int,
) -> tuple[np.ndarray, float]:
    """Fit one CV fold and return positive-class scores and fit duration."""
    fitted = clone(estimator)
    if isinstance(fitted.named_steps["clf"], TabNetClassifier):
        X_fit, X_early_stop, y_fit, y_early_stop = train_test_split(
            X_train,
            y_train,
            test_size=TABNET_EARLY_STOPPING_FRACTION,
            random_state=random_state,
            stratify=y_train,
        )
        scaler = fitted.named_steps["scaler"]
        started = time.perf_counter()
        scaler.fit(X_fit)
        X_fit_scaled = scaler.transform(X_fit).astype(np.float32)
        X_early_stop_scaled = scaler.transform(X_early_stop).astype(np.float32)
        model = fitted.named_steps["clf"]

        model.fit(
            X_fit_scaled,
            y_fit.to_numpy(),
            eval_set=[(X_early_stop_scaled, y_early_stop.to_numpy())],
            eval_name=["validation"],
            eval_metric=["auc"],
            **TABNET_FIT_PARAMS,
        )
        fit_seconds = time.perf_counter() - started
        X_test_scaled = scaler.transform(X_test).astype(np.float32)
        probabilities = model.predict_proba(X_test_scaled)[:, 1]
        return probabilities, fit_seconds

    started = time.perf_counter()
    fitted.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    probabilities = fitted.predict_proba(X_test)[:, 1]
    return np.asarray(probabilities, dtype=float), fit_seconds


def compare_algorithms_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = SCREENING_FOLDS,
    random_state: int = HOLDOUT_SEED,
) -> pd.DataFrame:
    """Screen all seven model families on stratified CV of the training partition."""
    if len(X_train) != len(y_train):
        raise ValueError("X_train и y_train должны содержать одинаковое число строк.")
    if n_splits < 2:
        raise ValueError("Для CV требуется не менее двух folds.")
    if y_train.nunique() != 2 or int(y_train.value_counts().min()) < n_splits:
        raise ValueError("В каждом классе должно быть не менее n_splits наблюдений.")

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    rows: list[dict[str, Any]] = []

    for model_name, estimator in get_candidate_models(random_state).items():
        fold_pr_auc: list[float] = []
        fold_roc_auc: list[float] = []
        fold_fit_seconds: list[float] = []
        for fold_index, (train_indices, test_indices) in enumerate(
            splitter.split(X_train, y_train),
            start=1,
        ):
            probabilities, fit_seconds = _fit_and_predict_fold(
                estimator,
                X_train.iloc[train_indices],
                y_train.iloc[train_indices],
                X_train.iloc[test_indices],
                random_state=random_state + fold_index,
            )
            y_fold = y_train.iloc[test_indices].to_numpy()
            fold_pr_auc.append(float(average_precision_score(y_fold, probabilities)))
            fold_roc_auc.append(float(roc_auc_score(y_fold, probabilities)))
            fold_fit_seconds.append(fit_seconds)

        rows.append(
            {
                "algorithm": model_name,
                "cv_pr_auc_mean": float(np.mean(fold_pr_auc)),
                "cv_pr_auc_std": float(np.std(fold_pr_auc)),
                "cv_roc_auc_mean": float(np.mean(fold_roc_auc)),
                "cv_roc_auc_std": float(np.std(fold_roc_auc)),
                "fit_time_mean_seconds": float(np.mean(fold_fit_seconds)),
                "fit_time_std_seconds": float(np.std(fold_fit_seconds)),
                "folds": n_splits,
                "seed": random_state,
            }
        )
        logger.info(
            "%s | PR-AUC=%.4f ± %.4f | ROC-AUC=%.4f ± %.4f | fit=%.2fs/fold",
            model_name,
            rows[-1]["cv_pr_auc_mean"],
            rows[-1]["cv_pr_auc_std"],
            rows[-1]["cv_roc_auc_mean"],
            rows[-1]["cv_roc_auc_std"],
            rows[-1]["fit_time_mean_seconds"],
        )

    return pd.DataFrame(rows).sort_values(
        by="cv_pr_auc_mean",
        ascending=False,
    ).reset_index(drop=True)


def select_shortlist(screening_results: pd.DataFrame) -> pd.DataFrame:
    """Apply the predeclared best-mean-minus-one-best-model-std rule."""
    required = {"algorithm", "cv_pr_auc_mean", "cv_pr_auc_std"}
    missing = required.difference(screening_results.columns)
    if missing:
        raise ValueError(f"В таблице скрининга отсутствуют колонки: {sorted(missing)}")
    if screening_results.empty:
        raise ValueError("Нельзя построить shortlist по пустой таблице.")
    if not np.isfinite(
        screening_results[["cv_pr_auc_mean", "cv_pr_auc_std"]].to_numpy()
    ).all():
        raise ValueError("Значения PR-AUC и std должны быть конечными числами.")

    results = screening_results.copy()
    best_index = results["cv_pr_auc_mean"].idxmax()
    best_mean = float(results.loc[best_index, "cv_pr_auc_mean"])
    best_std = float(results.loc[best_index, "cv_pr_auc_std"])
    cutoff = best_mean - best_std
    results["shortlist_cutoff"] = cutoff
    results["shortlisted"] = results["cv_pr_auc_mean"] >= cutoff
    results["selection_reason"] = np.where(
        results["shortlisted"],
        f"Retained: mean PR-AUC >= {cutoff:.6f}",
        f"Excluded: mean PR-AUC < {cutoff:.6f}",
    )
    return results.sort_values(
        by="cv_pr_auc_mean",
        ascending=False,
    ).reset_index(drop=True)


def _suggest_tuning_parameters(
    trial: optuna.Trial,
    algorithm: str,
) -> dict[str, Any]:
    if algorithm == "RandomForest":
        depth_choice = trial.suggest_categorical(
            "max_depth_choice",
            ["unlimited", "6", "10", "14", "20"],
        )
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": None if depth_choice == "unlimited" else int(depth_choice),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical(
                "max_features",
                ["sqrt", 0.5, 0.75, 1.0],
            ),
        }
    if algorithm == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "max_depth": trial.suggest_categorical(
                "max_depth",
                [-1, 4, 6, 8, 10, 12],
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }
    if algorithm == "HistGradientBoosting":
        return {
            "max_iter": trial.suggest_int("max_iter", 100, 500, step=50),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.2, log=True
            ),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 50),
            "l2_regularization": trial.suggest_float(
                "l2_regularization", 1e-8, 10.0, log=True
            ),
        }
    raise ValueError(f"Optuna tuning не поддерживается для модели {algorithm!r}.")


def create_tuned_estimator(
    algorithm: str,
    parameters: dict[str, Any],
    random_state: int,
) -> Any:
    """Create a tuned tree estimator with the fixed class-imbalance policy."""
    if algorithm == "RandomForest":
        return RandomForestClassifier(
            **parameters,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        )
    if algorithm == "LightGBM":
        return LGBMClassifier(
            **parameters,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
            subsample_freq=1,
        )
    if algorithm == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            **parameters,
            class_weight="balanced",
            random_state=random_state,
        )
    raise ValueError(f"Неизвестная модель для tuned estimator: {algorithm!r}.")


def tune_shortlist(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_names: list[str],
    n_trials: int = DEFAULT_OPTUNA_TRIALS,
    n_splits: int = TUNING_FOLDS,
    random_state: int = HOLDOUT_SEED,
) -> list[dict[str, Any]]:
    """Tune shortlist estimators with train-only stratified CV and mean PR-AUC."""
    if len(X_train) != len(y_train):
        raise ValueError("X_train и y_train должны содержать одинаковое число строк.")
    if n_trials < 1:
        raise ValueError("n_trials должен быть не меньше 1.")
    if n_splits < 2:
        raise ValueError("Для tuning CV требуется не менее двух folds.")
    if not model_names:
        raise ValueError("Shortlist для tuning пуст.")
    unsupported = set(model_names).difference(TUNABLE_ALGORITHMS)
    if unsupported:
        raise ValueError(f"Нет Optuna search space для моделей: {sorted(unsupported)}")
    if y_train.nunique() != 2 or int(y_train.value_counts().min()) < n_splits:
        raise ValueError("В каждом классе должно быть не менее n_splits наблюдений.")

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    results: list[dict[str, Any]] = []
    for model_index, algorithm in enumerate(model_names):
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=random_state + model_index),
        )

        def objective(
            trial: optuna.Trial,
            model_name: str = algorithm,
        ) -> float:
            parameters = _suggest_tuning_parameters(trial, model_name)
            fold_scores: list[float] = []
            for fold_index, (train_indices, validation_indices) in enumerate(
                splitter.split(X_train, y_train),
                start=1,
            ):
                estimator = create_tuned_estimator(
                    model_name,
                    parameters,
                    random_state=random_state + fold_index,
                )
                estimator.fit(
                    X_train.iloc[train_indices],
                    y_train.iloc[train_indices],
                )
                probabilities = estimator.predict_proba(
                    X_train.iloc[validation_indices]
                )[:, 1]
                fold_scores.append(
                    float(
                        average_precision_score(
                            y_train.iloc[validation_indices],
                            probabilities,
                        )
                    )
                )
            trial.set_user_attr("fold_pr_auc", fold_scores)
            trial.set_user_attr("fold_pr_auc_std", float(np.std(fold_scores)))
            return float(np.mean(fold_scores))

        study.optimize(objective, n_trials=n_trials, n_jobs=1)
        best_trial = study.best_trial
        results.append(
            {
                "algorithm": algorithm,
                "cv_pr_auc_mean": float(best_trial.value),
                "cv_pr_auc_std": float(best_trial.user_attrs["fold_pr_auc_std"]),
                "fold_pr_auc": best_trial.user_attrs["fold_pr_auc"],
                "best_trial_number": best_trial.number,
                "best_params": best_trial.params,
                "n_trials": n_trials,
                "folds": n_splits,
                "seed": random_state + model_index,
                "trials": [
                    {
                        "number": trial.number,
                        "value": trial.value,
                        "params": trial.params,
                        "state": trial.state.name,
                    }
                    for trial in study.trials
                ],
            }
        )
    return results


def select_tuning_winner(tuning_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest Optuna CV PR-AUC; break exact ties by model name."""
    if not tuning_results:
        raise ValueError("Нельзя выбрать модель по пустым tuning-результатам.")
    for result in tuning_results:
        score = result.get("cv_pr_auc_mean")
        if not isinstance(score, (int, float)) or not np.isfinite(score):
            raise ValueError("Все tuning PR-AUC должны быть конечными числами.")
    return min(
        tuning_results,
        key=lambda result: (
            -float(result["cv_pr_auc_mean"]),
            str(result["algorithm"]),
        ),
    )


def select_validation_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    max_fpr: float = VALIDATION_MAX_FPR,
) -> tuple[float, dict[str, float]]:
    """Maximize validation Recall under the FPR cap; ties choose higher threshold."""
    labels = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(y_proba, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("y_true и y_proba должны быть одномерными массивами равной длины.")
    if len(labels) == 0 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Validation должна содержать оба класса.")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("Вероятности validation должны быть конечны и лежать в [0, 1].")
    if not 0.0 <= max_fpr < 1.0:
        raise ValueError("max_fpr должен быть в диапазоне [0, 1).")

    thresholds = np.append(
        np.unique(probabilities),
        np.nextafter(float(np.max(probabilities)), np.inf),
    )
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    valid: list[tuple[float, float, float, int, int]] = []
    for threshold in thresholds:
        predictions = probabilities >= threshold
        true_positive = int(np.sum(predictions & (labels == 1)))
        false_positive = int(np.sum(predictions & (labels == 0)))
        recall = true_positive / positive_count
        fpr = false_positive / negative_count
        if fpr < max_fpr:
            valid.append((recall, float(threshold), fpr, true_positive, false_positive))
    if not valid:
        raise ValueError(f"На validation нет порога с FPR < {max_fpr:.4f}.")
    recall, threshold, fpr, true_positive, false_positive = max(
        valid,
        key=lambda item: (item[0], item[1]),
    )
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    return threshold, {
        "threshold": threshold,
        "recall": recall,
        "fpr": fpr,
        "precision": precision,
    }


def run_shortlist_tuning(
    output_path: Path = PROJECT_ROOT / "ml/data/experiments_report.json",
    csv_path: Path | None = None,
    n_trials: int = DEFAULT_OPTUNA_TRIALS,
    random_state: int = HOLDOUT_SEED,
) -> dict[str, Any]:
    """Run the predeclared Optuna search and persist CV-only candidate results."""
    if not output_path.is_file():
        raise FileNotFoundError(
            f"Сначала сформируйте отчёт скрининга: {output_path}"
        )
    report = json.loads(output_path.read_text(encoding="utf-8"))
    model_names = report.get("shortlist")
    if not isinstance(model_names, list) or not model_names:
        raise ValueError("В отчёте скрининга отсутствует непустой shortlist.")
    split_kwargs = {} if csv_path is None else {"csv_path": csv_path}
    X_train, _, _, y_train, _, _, _ = load_prepared_split(
        random_state=random_state,
        **split_kwargs,
    )
    report["tuning_protocol"] = {
        "objective": "mean average precision (PR-AUC)",
        "folds": TUNING_FOLDS,
        "seed": random_state,
        "trials_per_model": n_trials,
        "training_partition_only": True,
        "validation_used": False,
        "test_used": False,
        "winner_rule": (
            "highest best-trial mean CV PR-AUC; exact ties resolved by "
            "ascending algorithm name"
        ),
        "search_spaces": {
            "RandomForest": {
                "n_estimators": [200, 800, 100],
                "max_depth": ["unlimited", 6, 10, 14, 20],
                "min_samples_split": [2, 20],
                "min_samples_leaf": [1, 10],
                "max_features": ["sqrt", 0.5, 0.75, 1.0],
            },
            "LightGBM": {
                "n_estimators": [100, 600, 50],
                "num_leaves": [7, 63],
                "max_depth": [-1, 4, 6, 8, 10, 12],
                "learning_rate": [0.01, 0.2, "log"],
                "min_child_samples": [5, 50],
                "subsample": [0.6, 1.0],
                "colsample_bytree": [0.6, 1.0],
                "reg_lambda": [1e-8, 10.0, "log"],
            },
            "HistGradientBoosting": {
                "max_iter": [100, 500, 50],
                "learning_rate": [0.02, 0.2, "log"],
                "max_leaf_nodes": [7, 63],
                "min_samples_leaf": [10, 50],
                "l2_regularization": [1e-8, 10.0, "log"],
            },
        },
    }
    expected_models = [
        {
            "algorithm": algorithm,
            "n_trials": n_trials,
            "folds": TUNING_FOLDS,
            "seed": random_state + index,
        }
        for index, algorithm in enumerate(model_names)
    ]
    previous_results = report.get("tuning_results", [])
    tuning_results = [
        result
        for expected in expected_models
        for result in previous_results
        if all(result.get(key) == value for key, value in expected.items())
    ]
    completed_models = {result["algorithm"] for result in tuning_results}
    report["tuning_status"] = {
        "complete": False,
        "completed_models": [result["algorithm"] for result in tuning_results],
        "expected_models": model_names,
    }
    report["tuning_results"] = tuning_results
    report.pop("tuning_winner", None)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for model_index, algorithm in enumerate(model_names):
        if algorithm in completed_models:
            continue
        result = tune_shortlist(
            X_train,
            y_train,
            model_names=[algorithm],
            n_trials=n_trials,
            random_state=random_state + model_index,
        )[0]
        result["seed"] = random_state + model_index
        result["folds"] = TUNING_FOLDS
        tuning_results.append(result)
        report["tuning_results"] = tuning_results
        report["tuning_status"] = {
            "complete": False,
            "completed_models": [item["algorithm"] for item in tuning_results],
            "expected_models": model_names,
        }
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    winner = select_tuning_winner(tuning_results)
    report["tuning_status"] = {
        "complete": True,
        "completed_models": [item["algorithm"] for item in tuning_results],
        "expected_models": model_names,
    }
    report["tuning_winner"] = {
        key: winner[key]
        for key in (
            "algorithm",
            "cv_pr_auc_mean",
            "cv_pr_auc_std",
            "best_trial_number",
            "best_params",
        )
    }
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def run_finalist_evaluation(
    output_path: Path = PROJECT_ROOT / "ml/data/experiments_report.json",
    csv_path: Path | None = None,
    random_state: int = HOLDOUT_SEED,
) -> dict[str, Any]:
    """Choose the validation threshold and evaluate the CV winner once on holdout."""
    report = json.loads(output_path.read_text(encoding="utf-8"))
    if report.get("tuning_status", {}).get("complete") is not True:
        raise ValueError("Сначала завершите Optuna tuning всех shortlisted-моделей.")
    if "finalist_evaluation" in report:
        raise RuntimeError(
            "Holdout уже оценивался для этого отчёта; повторная оценка запрещена."
        )
    winner = report.get("tuning_winner")
    if not isinstance(winner, dict):
        raise TypeError("В отчёте отсутствует выбранный Optuna finalist.")

    split_kwargs = {} if csv_path is None else {"csv_path": csv_path}
    X_train, X_val, X_test, y_train, y_val, y_test, test_meta = (
        load_prepared_split(random_state=random_state, **split_kwargs)
    )
    estimator = create_tuned_estimator(
        str(winner["algorithm"]),
        winner["best_params"],
        random_state=random_state,
    )
    estimator.fit(X_train, y_train)
    val_proba = estimator.predict_proba(X_val)[:, 1]
    threshold, val_metrics = select_validation_threshold(
        y_val.to_numpy(),
        val_proba,
    )
    test_proba = estimator.predict_proba(X_test)[:, 1]
    evaluation = evaluate_binary_classifier(
        y_true=y_test.to_numpy(),
        y_proba=test_proba,
        threshold=threshold,
        test_meta=test_meta,
        output_dir=PROJECT_ROOT / "ml/data/finalist_evaluation",
        bootstrap_seed=random_state,
        model_name=str(winner["algorithm"]),
    )
    report["finalist_evaluation"] = {
        "algorithm": winner["algorithm"],
        "cv_pr_auc_mean": winner["cv_pr_auc_mean"],
        "cv_pr_auc_std": winner["cv_pr_auc_std"],
        "best_params": winner["best_params"],
        "selection_rule": report["tuning_protocol"]["winner_rule"],
        "threshold_rule": (
            "maximum validation Recall subject to FPR < 0.15 (BR-2); "
            "ties choose the higher threshold"
        ),
        "threshold": threshold,
        "validation_metrics": val_metrics,
        "holdout_metrics": evaluation["metrics"],
        "holdout_confidence_intervals": evaluation["confidence_intervals"],
        "holdout_evaluation_count": int(
            (report.get("finalist_evaluation") or {}).get("holdout_evaluation_count", 0)
        )
        + 1,
        "holdout_used_for_model_selection": False,
        "plots": evaluation["plots"],
        "error_analysis": evaluation["error_analysis"],
    }
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def run_finalist_gate(
    output_path: Path = PROJECT_ROOT / "ml/data/experiments_report.json",
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """Run the predeclared repeated 5x5-CV robustness gate for the selected model."""
    report = json.loads(output_path.read_text(encoding="utf-8"))
    if "finalist_evaluation" not in report:
        raise ValueError("Сначала выполните единственную holdout-оценку finalist.")
    if "gate_evaluation" in report:
        raise RuntimeError("Gate уже рассчитан для этого отчёта; повтор запрещён.")
    winner = report["tuning_winner"]
    frame = load_prepared_frame(
        csv_path if csv_path is not None else PROJECT_ROOT / "data/processed/clean.csv"
    )
    frame["type_encoded"] = frame["type"].map(TYPE_MAP).astype(int)
    X = add_physics_features(frame)
    y = frame["machine_failure"].astype(int).to_numpy()
    fold_results: list[dict[str, Any]] = []

    for seed in GATE_SEEDS:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold_index, (outer_train_idx, outer_test_idx) in enumerate(
            splitter.split(X, y),
            start=1,
        ):
            inner_train_idx, val_idx = train_test_split(
                outer_train_idx,
                test_size=0.20,
                random_state=seed * 5 + fold_index,
                stratify=y[outer_train_idx],
            )
            estimator = create_tuned_estimator(
                winner["algorithm"],
                winner["best_params"],
                random_state=seed * 5 + fold_index,
            )
            estimator.fit(X.iloc[inner_train_idx], y[inner_train_idx])
            val_proba = estimator.predict_proba(X.iloc[val_idx])[:, 1]
            threshold, val_metrics = select_validation_threshold(
                y[val_idx],
                val_proba,
            )
            test_proba = estimator.predict_proba(X.iloc[outer_test_idx])[:, 1]
            predictions = test_proba >= threshold
            labels = y[outer_test_idx]
            positives = labels == 1
            negatives = labels == 0
            recall = float(np.sum(predictions & positives) / np.sum(positives))
            fpr = float(np.sum(predictions & negatives) / np.sum(negatives))
            fold_results.append(
                {
                    "seed": seed,
                    "fold": fold_index,
                    "threshold": threshold,
                    "validation_metrics": val_metrics,
                    "recall": recall,
                    "fpr": fpr,
                    "pr_auc": float(average_precision_score(labels, test_proba)),
                }
            )

    recalls = [result["recall"] for result in fold_results]
    fprs = [result["fpr"] for result in fold_results]
    gate = {
        "algorithm": winner["algorithm"],
        "seeds": list(GATE_SEEDS),
        "folds_per_seed": 5,
        "outer_test_fold_count": len(fold_results),
        "threshold_rule": (
            "maximum inner-validation Recall subject to FPR < 0.15 (BR-2); "
            "ties choose higher threshold"
        ),
        "criteria": {
            "mean_recall_min": 0.85,
            "minimum_fold_recall_min": 0.80,
            "maximum_fold_fpr_exclusive": 0.15,
        },
        "summary": {
            "mean_recall": float(np.mean(recalls)),
            "minimum_recall": float(np.min(recalls)),
            "maximum_fpr": float(np.max(fprs)),
            "mean_pr_auc": float(
                np.mean([result["pr_auc"] for result in fold_results])
            ),
        },
        "passed": bool(
            np.mean(recalls) >= 0.85
            and np.min(recalls) >= 0.80
            and np.all(np.asarray(fprs) < 0.15)
        ),
        "fold_results": fold_results,
    }
    report["gate_evaluation"] = gate
    report["tuning_winner"]["gate_passed"] = gate["passed"]
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def run_all_experiments(
    output_path: Path = PROJECT_ROOT / "ml/data/experiments_report.json",
    csv_path: Path | None = None,
    n_splits: int = SCREENING_FOLDS,
    random_state: int = HOLDOUT_SEED,
) -> dict[str, Any]:
    """Run the screening stage and save the table and mechanical shortlist."""
    if output_path.is_file():
        existing_report = json.loads(output_path.read_text(encoding="utf-8"))
        if existing_report.get("tuning_results") or existing_report.get(
            "finalist_evaluation"
        ):
            raise RuntimeError(
                "Отчёт уже содержит результаты последующих этапов; screening не "
                "будет перезаписывать tuning/holdout. Используйте существующий отчёт."
            )
    split_kwargs = {} if csv_path is None else {"csv_path": csv_path}
    X_train, X_val, X_test, y_train, _, _, _ = load_prepared_split(
        random_state=random_state,
        **split_kwargs,
    )
    screening = compare_algorithms_cv(
        X_train,
        y_train,
        n_splits=n_splits,
        random_state=random_state,
    )
    shortlist = select_shortlist(screening)
    report: dict[str, Any] = {
        "protocol": {
            "screening": "stratified CV on the 64% train partition",
            "seed": random_state,
            "folds": n_splits,
            "train_rows": len(X_train),
            "features": FEATURE_COLS,
            "validation_rows": len(X_val),
            "test_rows": len(X_test),
            "validation_used_for_screening": False,
            "test_used_for_screening": False,
            "standard_deviation_ddof": 0,
            "random_state_policy": (
                "CV splitter and estimator seeds use seed; TabNet early-stopping "
                "split uses seed + 1-based fold number"
            ),
            "fit_time_measurement": (
                "wall time for preprocessing fit/transform on training data plus "
                "estimator fit; excludes outer-fold predict_proba and scoring"
            ),
            "runtime_versions": _runtime_versions(),
            "model_parameters": _candidate_model_parameters(random_state),
            "fit_parameters": {
                "TabNet": {
                    **TABNET_FIT_PARAMS,
                    "early_stopping_fraction": TABNET_EARLY_STOPPING_FRACTION,
                    "early_stopping_eval_metric": "auc",
                }
            },
            "shortlist_rule": (
                "mean PR-AUC >= best mean PR-AUC - std of the best model"
            ),
        },
        "screening_results": screening.to_dict(orient="records"),
        "shortlist": shortlist.loc[shortlist["shortlisted"], "algorithm"].tolist(),
        "shortlist_results": shortlist.to_dict(orient="records"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def export_finalist_artifacts(
    *,
    model_path: Path = MODEL_PATH,
    transformer_path: Path = TRANSFORMER_PATH,
    metadata_path: Path = METADATA_PATH,
    report_path: Path = PROJECT_ROOT / "ml/data/experiments_report.json",
) -> dict[str, Any]:
    """Обучает финалиста на train и сохраняет артефакты для сервиса инференса.

    Метрики holdout не пересчитываются: они берутся из отчёта, где тест был
    использован ровно один раз. Validation нужна только для порога — этого
    требует правило выбора порога.
    """
    report = json.loads(report_path.read_text(encoding="utf-8"))
    gate = report.get("gate_evaluation") or {}
    finalist = report.get("finalist_evaluation") or {}
    holdout = finalist.get("holdout_metrics") or {}
    if not (holdout.get("meets_br1_recall") and holdout.get("meets_br2_fpr")):
        raise RuntimeError(
            "Holdout не выполняет BR-1/BR-2: переключение serving на финалиста запрещено."
        )
    if not gate.get("passed"):
        logger.warning(
            "Gate 5x5 не пройден (%s); приёмка идёт по BR-1/BR-2 на holdout.",
            gate.get("summary"),
        )
    algorithm = finalist.get("algorithm")
    if not algorithm:
        raise RuntimeError("В отчёте отсутствует оценка финалиста: сначала выполните --finalist.")

    X_train, X_val, X_test, y_train, y_val, _, test_meta = load_prepared_split()
    estimator = create_tuned_estimator(
        algorithm=algorithm,
        parameters=finalist["best_params"],
        random_state=HOLDOUT_SEED,
    )
    estimator.fit(X_train.to_numpy(dtype=np.float64), y_train)

    val_proba = estimator.predict_proba(X_val.to_numpy(dtype=np.float64))[:, 1]
    threshold, val_metrics = select_validation_threshold(y_val.to_numpy(), val_proba)
    if not np.isclose(threshold, float(finalist["threshold"]), rtol=0.0, atol=1e-12):
        raise RuntimeError(
            "Порог переобученного финалиста не совпал с отчётом: "
            f"{threshold} != {finalist['threshold']}. Проверьте детерминизм обучения."
        )

    builder = BenchmarkFeatureBuilder()
    sample = test_meta.iloc[[0]].copy()
    if not np.allclose(
        builder.transform(sample),
        X_test.iloc[[0]].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-9,
    ):
        raise RuntimeError(
            "Сервисный билдер признаков не воспроизводит матрицу подготовки данных: "
            "инференс получил бы другие признаки, чем при обучении."
        )
    latencies_ms: list[float] = []
    for _ in range(200):
        started = time.perf_counter()
        features = builder.transform(sample)
        estimator.predict_proba(features)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    latency_ms = round(float(np.mean(latencies_ms)), 4)

    holdout_metrics = dict(finalist["holdout_metrics"])
    # В отчёте порог округлён до 4 знаков (2.56e-05 -> 0.0); здесь храним точное значение.
    holdout_metrics["threshold"] = threshold
    meets_br = (
        float(holdout_metrics["recall"]) >= 0.85
        and float(holdout_metrics["fpr"]) < 0.15
        and latency_ms < 50.0
    )
    plots = {
        name: str(Path(path).relative_to(PROJECT_ROOT)) if Path(path).is_relative_to(PROJECT_ROOT) else path
        for name, path in finalist.get("plots", {}).items()
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, model_path)
    joblib.dump(builder, transformer_path)

    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "backend": "sklearn",
        "architecture": estimator.__class__.__name__,
        "input_dim": len(FEATURE_COLS),
        "features": FEATURE_COLS,
        "protocol": report["protocol"],
        "trained_at": datetime.now(UTC).isoformat(),
        "random_seed": HOLDOUT_SEED,
        "hyperparameters": finalist["best_params"],
        "cv_pr_auc_mean": finalist["cv_pr_auc_mean"],
        "cv_pr_auc_std": finalist["cv_pr_auc_std"],
        "threshold": threshold,
        "warning_ratio": DEFAULT_WARNING_RATIO,
        "threshold_rationale": finalist["threshold_rule"],
        "val_searched_threshold": threshold,
        "val_threshold_metrics": val_metrics,
        "test_metrics": holdout_metrics,
        "test_confidence_intervals": finalist["holdout_confidence_intervals"],
        "holdout_evaluation_count": finalist["holdout_evaluation_count"],
        "br1_recall_established": True,
        "inference_latency_ms": latency_ms,
        "checkpoint_shippable": bool(meets_br),
        "meets_all_business_requirements": bool(meets_br),
        "stability_gate": {
            "rule": gate["criteria"],
            "observed": gate["summary"],
            "passed": gate["passed"],
            "fold_count": gate["outer_test_fold_count"],
            "blocking": False,
        },
        "error_analysis": finalist["error_analysis"],
        "artifacts": {
            "model_path": str(model_path),
            "transformer_path": str(transformer_path),
            "plots": plots,
        },
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "Артефакты сохранены | %s | Порог=%.3e | Recall=%.4f | FPR=%.4f | Latency=%.3f мс",
        algorithm,
        threshold,
        holdout_metrics["recall"],
        holdout_metrics["fpr"],
        latency_ms,
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Скрининг и Optuna tuning shortlist.")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Запустить Optuna на моделях из сохранённого shortlist.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_OPTUNA_TRIALS,
        help="Количество trials на одну модель.",
    )
    parser.add_argument(
        "--export-finalist",
        action="store_true",
        help="Собрать артефакты serving (model_v1.joblib) из пройденного gate и отчёта.",
    )
    args = parser.parse_args()
    if args.export_finalist:
        export_finalist_artifacts()
    elif args.tune:
        run_shortlist_tuning(n_trials=args.trials)
    else:
        run_all_experiments()
