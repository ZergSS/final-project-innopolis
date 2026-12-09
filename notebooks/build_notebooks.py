"""Скрипт генерации рабочих ноутбуков аттестации (02, 03, 04) в формате nbformat v4."""
from __future__ import annotations

import json
from pathlib import Path


def make_notebook(cells: list[tuple[str, str]]) -> dict:
    nb_cells = []
    for cell_type, source in cells:
        lines = [line + "\n" for line in source.strip().splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell = {
            "cell_type": cell_type,
            "metadata": {},
            "source": lines,
        }
        if cell_type == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb_cells.append(cell)

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3.13", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "cells": nb_cells,
    }


NOTEBOOKS: dict[str, list[tuple[str, str]]] = {
    "notebooks/02_baseline_model.ipynb": [
        ("markdown", "# 02. Baseline-модели (Блок 3.1 аттестации)\nОбучение `LogisticRegression` и `DecisionTreeClassifier` на 6 сырых признаках, оценка на базовом пороге `0.50` и проверка выполнения бизнес-требований **BR-1** (`Recall ≥ 0.85`) и **BR-2** (`FPR < 0.15`)."),
        ("code", "import pandas as pd\nfrom ml.baseline import run_baselines\n\nresults = run_baselines()\ndf_base = pd.DataFrame([r.__dict__ for r in results])\ndf_base"),
        ("markdown", "## Выводы по базовой линии\nПри стандартном пороге `0.50` ни одна из baseline-моделей не достигает целевого `Recall ≥ 0.85` из-за сильного дисбаланса классов (3.39% отказов). Требуются компенсация весов классов (`pos_weight`) и калибровка порога принятия решения."),
    ],
    "notebooks/03_model_experiments.ipynb": [
        ("markdown", "# 03. Сравнение алгоритмов, кросс-валидация и проверка гипотез H1–H5 (Блок 3.2)\nСравнение 5 семейств моделей на 5-fold `StratifiedKFold`, подбор гиперпараметров и экспериментальная проверка гипотез из `docs/03_experiments_plan.md`."),
        ("code", "import pandas as pd\nfrom ml.baseline import load_prepared_split\nfrom ml.experiments import compare_algorithms_cv, tune_hyperparameters, verify_hypotheses\n\nX_train, X_test, y_train, y_test, _ = load_prepared_split()\ncv_df = compare_algorithms_cv(X_train, y_train)\ncv_df"),
        ("code", "tuned = tune_hyperparameters(X_train, y_train)\npd.DataFrame(tuned).T"),
        ("code", "hyp_report = verify_hypotheses(X_train, X_test, y_train, y_test)\npd.DataFrame(hyp_report).T"),
    ],
    "notebooks/04_final_model.ipynb": [
        ("markdown", "# 04. Финальная модель PyTorch MLP, калибровка порога и анализ ошибок (Блок 3.3)\nОбучение `BinaryClassifier` с `BCEWithLogitsLoss(pos_weight=...)`, выбор порога `0.70` под **BR-1/BR-2**, анализ ошибок FP/FN по подтипам отказов и замер латентности инференса (`< 50 мс`)."),
        ("code", "import time\nimport numpy as np\nimport pandas as pd\nfrom ml.inference import InferenceService\nfrom ml.baseline import load_prepared_split\nfrom ml.evaluate import analyze_prediction_errors\n\n_, X_test, _, y_test, test_meta = load_prepared_split()\nservice = InferenceService()\n\n# Замер латентности одиночного запроса (BR-3 < 50 мс)\nsample = test_meta.iloc[0].to_dict()\nlatencies_ms = []\nfor _ in range(100):\n    t0 = time.perf_counter()\n    service.predict_single(\n        machine_type=sample['type'],\n        air_temperature_k=sample['air_temperature_k'],\n        process_temperature_k=sample['process_temperature_k'],\n        rotational_speed_rpm=int(sample['rotational_speed_rpm']),\n        torque_nm=sample['torque_nm'],\n        tool_wear_min=int(sample['tool_wear_min']),\n    )\n    latencies_ms.append((time.perf_counter() - t0) * 1000)\n\nprint(f'Средняя латентность: {np.mean(latencies_ms):.3f} мс | p95: {np.percentile(latencies_ms, 95):.3f} мс')"),
        ("code", "# Глубокий анализ ошибок модели (Confusion Matrix + разбивка по TWF/HDF/PWF/OSF/RNF)\nprobas = np.array([\n    service.predict_single(\n        machine_type=row['type'],\n        air_temperature_k=row['air_temperature_k'],\n        process_temperature_k=row['process_temperature_k'],\n        rotational_speed_rpm=int(row['rotational_speed_rpm']),\n        torque_nm=row['torque_nm'],\n        tool_wear_min=int(row['tool_wear_min']),\n    )['failure_probability']\n    for _, row in test_meta.iterrows()\n])\nerror_report = analyze_prediction_errors(test_meta, y_test.to_numpy(), probas, threshold=0.70)\nerror_report"),
    ],
}


if __name__ == "__main__":
    for path_str, cells in NOTEBOOKS.items():
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_notebook(cells), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Создан ноутбук: {path}")