"""Сравнение алгоритмов, кросс-валидация, подбор гиперпараметров и проверка гипотез H1-H5.

Запуск:
    python -m ml.experiments
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC

from ml.baseline import FEATURE_COLS, load_prepared_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml.experiments")


def get_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Возвращает 5 алгоритмов с корректным масштабированием внутри Pipeline (без утечки)."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=random_state, n_jobs=-1)),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=random_state)),
            ]
        ),
        "SVM_RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "MLP_NeuralNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=random_state)),
            ]
        ),
    }


def compare_algorithms_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Оценивает все модели по 5-fold StratifiedKFold (ROC-AUC, PR-AUC)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, Any]] = []

    for name, pipe in get_candidate_models(random_state).items():
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=-1,
        )
        rows.append(
            {
                "algorithm": name,
                "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
                "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
                "cv_pr_auc_mean": round(float(np.mean(scores["test_pr_auc"])), 4),
                "cv_pr_auc_std": round(float(np.std(scores["test_pr_auc"])), 4),
            }
        )

    summary_df = pd.DataFrame(rows).sort_values(by="cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    logger.info("Результаты 5-fold CV:\n%s", summary_df.to_string(index=False))
    return summary_df


def tune_hyperparameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, dict[str, Any]]:
    """Подбор гиперпараметров для 4 ключевых семейств моделей по метрике PR-AUC."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    search_spaces: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=random_state))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0], "clf__class_weight": [None, "balanced"]},
        ),
        "RandomForest": (
            Pipeline([("clf", RandomForestClassifier(random_state=random_state, n_jobs=-1))]),
            {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [6, 10, 14, None],
                "clf__min_samples_leaf": [1, 2, 5],
                "clf__class_weight": ["balanced", "balanced_subsample"],
            },
        ),
        "HistGradientBoosting": (
            Pipeline([("clf", HistGradientBoostingClassifier(random_state=random_state))]),
            {
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__max_depth": [4, 6, 8],
                "clf__l2_regularization": [0.0, 1.0, 5.0],
            },
        ),
        "MLP_NeuralNet": (
            Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(max_iter=400, early_stopping=True, random_state=random_state))]),
            {
                "clf__hidden_layer_sizes": [(64, 32), (128, 64), (64, 32, 16)],
                "clf__alpha": [1e-4, 1e-3, 1e-2],
                "clf__learning_rate_init": [1e-3, 3e-3],
            },
        ),
    }

    best_results: dict[str, dict[str, Any]] = {}
    for name, (pipe, grid) in search_spaces.items():
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=8,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_results[name] = {
            "best_cv_pr_auc": round(float(search.best_score_), 4),
            "best_params": search.best_params_,
        }
        logger.info("Тюнинг %s -> PR-AUC=%.4f | params=%s", name, search.best_score_, search.best_params_)

    return best_results


def verify_hypotheses(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Проверяет гипотезы H1-H5 из docs/03_experiments_plan.md."""
    y_test_np = y_test.to_numpy()
    report: dict[str, dict[str, Any]] = {}

    # H1: влияние балансировки весов классов на Recall при бюджете FPR < 0.15
    lr_unweighted = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]).fit(X_train, y_train)
    lr_weighted = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))]).fit(X_train, y_train)

    def max_recall_under_fpr(proba: np.ndarray, max_fpr: float = 0.15) -> float:
        fpr, tpr, _ = roc_curve(y_test_np, proba)
        valid = tpr[fpr < max_fpr]
        return float(np.max(valid)) if len(valid) > 0 else 0.0

    rec_unw = max_recall_under_fpr(lr_unweighted.predict_proba(X_test)[:, 1])
    rec_w = max_recall_under_fpr(lr_weighted.predict_proba(X_test)[:, 1])
    report["H1_class_weighting"] = {
        "recall_unweighted_at_fpr15": round(rec_unw, 4),
        "recall_weighted_at_fpr15": round(rec_w, 4),
        "confirmed": rec_w >= rec_unw,
    }

    # H2: MLP > LogReg по PR-AUC
    mlp = Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=42))]).fit(X_train, y_train)
    pr_lr = float(average_precision_score(y_test_np, lr_weighted.predict_proba(X_test)[:, 1]))
    pr_mlp = float(average_precision_score(y_test_np, mlp.predict_proba(X_test)[:, 1]))
    report["H2_mlp_vs_logreg"] = {
        "pr_auc_logreg": round(pr_lr, 4),
        "pr_auc_mlp": round(pr_mlp, 4),
        "delta": round(pr_mlp - pr_lr, 4),
        "confirmed": (pr_mlp - pr_lr) > 0.02,
    }

    # H3: Порог по бизнес-критерию закрывает Recall >= 0.85 при FPR < 0.15
    mlp_proba = mlp.predict_proba(X_test)[:, 1]
    best_thr = 0.50
    best_rec = 0.0
    best_fpr = 1.0
    for thr in np.linspace(0.05, 0.95, 91):
        pred = (mlp_proba >= thr).astype(int)
        rec = float(recall_score(y_test_np, pred))
        fp = int(np.sum((pred == 1) & (y_test_np == 0)))
        tn = int(np.sum((pred == 0) & (y_test_np == 0)))
        fpr = fp / (fp + tn)
        if fpr < 0.15 and rec > best_rec:
            best_rec = rec
            best_fpr = fpr
            best_thr = float(round(thr, 3))

    report["H3_business_threshold"] = {
        "optimal_threshold": best_thr,
        "recall_at_threshold": round(best_rec, 4),
        "fpr_at_threshold": round(best_fpr, 4),
        "confirmed": best_rec >= 0.85 and best_fpr < 0.15,
    }

    # H4: Ordinal vs One-Hot encoding для Type
    ohe_pre = ColumnTransformer(
        [
            ("ohe", OneHotEncoder(drop="first"), ["type_encoded"]),
            ("num", StandardScaler(), [c for c in FEATURE_COLS if c != "type_encoded"]),
        ]
    )
    mlp_ohe = Pipeline([("pre", ohe_pre), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=42))]).fit(X_train, y_train)
    auc_ord = float(roc_auc_score(y_test_np, mlp_proba))
    auc_ohe = float(roc_auc_score(y_test_np, mlp_ohe.predict_proba(X_test)[:, 1]))
    report["H4_ordinal_vs_onehot"] = {
        "roc_auc_ordinal": round(auc_ord, 4),
        "roc_auc_onehot": round(auc_ohe, 4),
        "confirmed": auc_ord >= (auc_ohe - 0.005),
    }

    # H5: Ablation study производных физических признаков
    def add_physics(frame: pd.DataFrame) -> pd.DataFrame:
        ext = frame.copy()
        ext["temp_delta_k"] = ext["process_temperature_k"] - ext["air_temperature_k"]
        ext["mechanical_power_w"] = ext["torque_nm"] * ext["rotational_speed_rpm"] * 2.0 * np.pi / 60.0
        ext["torque_wear_product"] = ext["torque_nm"] * ext["tool_wear_min"]
        return ext

    mlp_phys = Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=42))]).fit(add_physics(X_train), y_train)
    pr_phys = float(average_precision_score(y_test_np, mlp_phys.predict_proba(add_physics(X_test))[:, 1]))
    report["H5_physics_features"] = {
        "pr_auc_base": round(pr_mlp, 4),
        "pr_auc_with_physics": round(pr_phys, 4),
        "delta": round(pr_phys - pr_mlp, 4),
        "confirmed": (pr_phys - pr_mlp) > 0.03 and pr_phys < 0.99,
    }

    return report


def run_all_experiments(output_path: Path = Path("ml/data/experiments_report.json")) -> dict[str, Any]:
    """Запускает полный цикл экспериментов Блока 3.2 и сохраняет сводный JSON-отчёт."""
    X_train, X_test, y_train, y_test, _ = load_prepared_split()
    cv_df = compare_algorithms_cv(X_train, y_train)
    tuned = tune_hyperparameters(X_train, y_train)
    hypotheses = verify_hypotheses(X_train, X_test, y_train, y_test)

    full_report = {
        "cv_comparison": cv_df.to_dict(orient="records"),
        "hyperparameter_tuning": tuned,
        "hypotheses_verification": hypotheses,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Отчёт экспериментов сохранён в %s", output_path)
    return full_report


if __name__ == "__main__":
    run_all_experiments()