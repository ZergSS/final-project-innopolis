"""Reproducible seven-family CV screening for AI4I 2020."""
from __future__ import annotations

import json
import logging
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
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

from ml.baseline import FEATURE_COLS, load_prepared_split
from ml.config import HOLDOUT_SEED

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


def run_all_experiments(
    output_path: Path = PROJECT_ROOT / "ml/data/experiments_report.json",
    csv_path: Path | None = None,
    n_splits: int = SCREENING_FOLDS,
    random_state: int = HOLDOUT_SEED,
) -> dict[str, Any]:
    """Run the screening stage and save the table and mechanical shortlist."""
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


if __name__ == "__main__":
    run_all_experiments()
