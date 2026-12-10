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
        ("markdown", "# 02. Скрининг семейств моделей\nСемь фиксированных представителей сравниваются на 5-fold Stratified CV только внутри train-части split 64/16/20 (seed 42). Validation и test на этом этапе не используются."),
        ("code", "import sys\nfrom pathlib import Path\n\nimport pandas as pd\n\nproject_root = next(\n    (parent for parent in (Path.cwd(), *Path.cwd().parents) if (parent / \"ml\" / \"experiments.py\").is_file()),\n    None,\n)\nif project_root is None:\n    raise FileNotFoundError(\"Не найден корень проекта с ml/experiments.py.\")\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\n\nfrom ml.experiments import run_all_experiments\n\nreport = run_all_experiments(csv_path=project_root / \"data\" / \"processed\" / \"clean.csv\")\ndf_screening = pd.DataFrame(report[\"screening_results\"])\ndf_screening"),
        ("markdown", "## Shortlist\nВ shortlist попадают модели с mean PR-AUC не ниже `best mean PR-AUC − std лучшей модели`. Подбор гиперпараметров и порога выполняется последующими этапами; test здесь не используется."),
        ("code", "df_shortlist = pd.DataFrame(report[\"shortlist_results\"])\ndf_shortlist"),
    ],
    "notebooks/03_model_experiments.ipynb": [
        ("markdown", "# 03. Скрининг и Optuna shortlist\nСначала выполните screening в notebook 02. Следующая ячейка запускает 50 Optuna trials на каждую shortlisted-модель, только на train-части и с 5-fold CV. Повторный запуск переиспользует завершённые результаты."),
        ("code", "import json\nimport sys\nfrom pathlib import Path\n\nimport pandas as pd\n\nproject_root = next(\n    (parent for parent in (Path.cwd(), *Path.cwd().parents) if (parent / \"ml\" / \"experiments.py\").is_file()),\n    None,\n)\nif project_root is None:\n    raise FileNotFoundError(\"Не найден корень проекта с ml/experiments.py.\")\nif str(project_root) not in sys.path:\n    sys.path.insert(0, str(project_root))\nreport_path = project_root / \"ml\" / \"data\" / \"experiments_report.json\"\nif not report_path.is_file():\n    raise FileNotFoundError(\"Сначала выполните notebook 02 для запуска screening.\")\nreport = json.loads(report_path.read_text(encoding=\"utf-8\"))\ncv_df = pd.DataFrame(report[\"screening_results\"])\ncv_df"),
        ("code", "from ml.experiments import run_shortlist_tuning\n\nreport = run_shortlist_tuning(csv_path=project_root / \"data\" / \"processed\" / \"clean.csv\")\ntuning_df = pd.DataFrame(report[\"tuning_results\"])\ntuning_df[[\"algorithm\", \"cv_pr_auc_mean\", \"cv_pr_auc_std\", \"best_trial_number\", \"best_params\"]]"),
        ("code", "shortlist_df = pd.DataFrame(report[\"shortlist_results\"])\nshortlist_df"),
        ("code", "report[\"tuning_winner\"]"),
        ("code", "shortlist_df.loc[shortlist_df[\"shortlisted\"], [\"algorithm\", \"cv_pr_auc_mean\", \"cv_pr_auc_std\", \"selection_reason\"]]"),
    ],
    "notebooks/04_final_model.ipynb": [
        ("markdown", "# 04. Финальная модель PyTorch MLP, калибровка порога и анализ ошибок (Блок 3.3)\nОбучение `BinaryClassifier` с `BCEWithLogitsLoss(pos_weight=...)`, выбор порога `0.70` под **BR-1/BR-2**, анализ ошибок FP/FN по подтипам отказов и замер латентности инференса (`< 50 мс`)."),
        ("code", "import time\n\nimport numpy as np\n\nfrom ml.baseline import load_prepared_split\nfrom ml.evaluate import analyze_prediction_errors\nfrom ml.inference import InferenceService\n\n_, _, X_test, _, _, y_test, test_meta = load_prepared_split()\nservice = InferenceService()\n\n# Замер латентности одиночного запроса (BR-3 < 50 мс)\nsample = test_meta.iloc[0].to_dict()\nlatencies_ms = []\nfor _ in range(100):\n    t0 = time.perf_counter()\n    service.predict_single(\n        machine_type=sample['type'],\n        air_temperature_k=sample['air_temperature_k'],\n        process_temperature_k=sample['process_temperature_k'],\n        rotational_speed_rpm=int(sample['rotational_speed_rpm']),\n        torque_nm=sample['torque_nm'],\n        tool_wear_min=int(sample['tool_wear_min']),\n    )\n    latencies_ms.append((time.perf_counter() - t0) * 1000)\n\nprint(f'Средняя латентность: {np.mean(latencies_ms):.3f} мс | p95: {np.percentile(latencies_ms, 95):.3f} мс')"),
        ("code", "# Глубокий анализ ошибок модели (Confusion Matrix + разбивка по TWF/HDF/PWF/OSF/RNF)\nprobas = np.array([\n    service.predict_single(\n        machine_type=row['type'],\n        air_temperature_k=row['air_temperature_k'],\n        process_temperature_k=row['process_temperature_k'],\n        rotational_speed_rpm=int(row['rotational_speed_rpm']),\n        torque_nm=row['torque_nm'],\n        tool_wear_min=int(row['tool_wear_min']),\n    )['failure_probability']\n    for _, row in test_meta.iterrows()\n])\nerror_report = analyze_prediction_errors(test_meta, y_test.to_numpy(), probas, threshold=0.70)\nerror_report"),
    ],
}


if __name__ == "__main__":
    for path_str, cells in NOTEBOOKS.items():
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_notebook(cells), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Создан ноутбук: {path}")