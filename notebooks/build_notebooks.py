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
        ("markdown", "# 04. Production-модель v2: порог, метрики holdout и анализ ошибок\nАртефакты `model_v2.joblib`, `transformer_v2.joblib` и `metadata_v2.json` собирает `ml.experiments --export-finalist` из пройденного gate (HistGradientBoosting, split 64/16/20, seed 42). Порог выбран только на validation при бюджете FPR ≤ 0.10 (запас 5 п.п. к BR-2 < 0.15); holdout используется один раз — для итоговых метрик и доверительных интервалов. Ноутбук артефакты не переобучает: он читает `metadata_v2.json`, проверяет метрики, латентность одиночного инференса (BR-3 < 50 мс) и разбирает ошибки FP/FN."),
        ("code", "import json\nimport os\nimport time\nfrom pathlib import Path\n\nimport numpy as np\nfrom IPython.display import Image, display\n\nif Path.cwd().name == \"notebooks\":\n    os.chdir(\"..\")\n\nfrom ml.baseline import load_prepared_split\nfrom ml.evaluate import analyze_prediction_errors\nfrom ml.inference import InferenceService\n\nservice = InferenceService()\nservice.load_artifacts()\nmetadata = service.metadata\n\nprint(f\"Порог модели: {metadata['threshold']:.2e}\")\nprint(\"Правило выбора порога:\", metadata[\"threshold_rationale\"])\nprint(\"Validation при выбранном пороге:\", metadata[\"val_threshold_metrics\"])\nprint(\"Holdout:\", metadata[\"test_metrics\"])\nprint(\"CI holdout (95%):\", metadata[\"test_confidence_intervals\"])\nprint(f\"BR-1 (Recall >= 0.85): {metadata['test_metrics']['meets_br1_recall']} | BR-2 (FPR < 0.15): {metadata['test_metrics']['meets_br2_fpr']}\")\nprint(f\"Латентность из metadata: {metadata['inference_latency_ms']} мс\")"),
        ("code", "# Замер латентности одиночного запроса на holdout-примере (BR-3 < 50 мс)\n_, _, X_test, _, _, y_test, test_meta = load_prepared_split()\nsample = test_meta.iloc[0].to_dict()\nlatencies_ms = []\nfor _ in range(100):\n    t0 = time.perf_counter()\n    service.predict_single(\n        machine_type=sample['type'],\n        air_temperature_k=sample['air_temperature_k'],\n        process_temperature_k=sample['process_temperature_k'],\n        rotational_speed_rpm=int(sample['rotational_speed_rpm']),\n        torque_nm=sample['torque_nm'],\n        tool_wear_min=int(sample['tool_wear_min']),\n    )\n    latencies_ms.append((time.perf_counter() - t0) * 1000)\n\nmean_latency = float(np.mean(latencies_ms))\np95_latency = float(np.percentile(latencies_ms, 95))\nprint(f'Средняя латентность: {mean_latency:.3f} мс | p95: {p95_latency:.3f} мс | BR-3 (< 50 мс): {mean_latency < 50}')"),
        ("code", "# Анализ ошибок на holdout при рабочем пороге модели (разбивка FN по TWF/HDF/PWF/OSF/RNF)\nprobas = np.array([\n    service.predict_single(\n        machine_type=row['type'],\n        air_temperature_k=row['air_temperature_k'],\n        process_temperature_k=row['process_temperature_k'],\n        rotational_speed_rpm=int(row['rotational_speed_rpm']),\n        torque_nm=row['torque_nm'],\n        tool_wear_min=int(row['tool_wear_min']),\n    )['failure_probability']\n    for _, row in test_meta.iterrows()\n])\nerror_report = analyze_prediction_errors(test_meta, y_test.to_numpy(), probas, threshold=service.threshold)\nprint('Совпадает с error_analysis в metadata:', error_report == metadata['error_analysis'])\nerror_report"),
        ("markdown", "## Сохранение сводки прогона\nСводка фиксируется в `ml/data/final_model_run.json`: порог, метрики validation и holdout, доверительные интервалы, разбор ошибок и измеренная латентность. Файл перезаписывается при каждом прогоне ноутбука и служит артефактом приёмки."),
        ("code", "finalist_report = {\n    \"model_version\": metadata[\"model_version\"],\n    \"threshold\": metadata[\"threshold\"],\n    \"threshold_rule\": metadata[\"threshold_rationale\"],\n    \"validation\": metadata[\"val_threshold_metrics\"],\n    \"holdout\": metadata[\"test_metrics\"],\n    \"holdout_ci\": metadata[\"test_confidence_intervals\"],\n    \"error_analysis\": error_report,\n    \"latency_ms\": {\"mean\": round(mean_latency, 4), \"p95\": round(p95_latency, 4), \"br3_limit\": 50},\n    \"checks\": {\n        \"br1_recall\": bool(metadata[\"test_metrics\"][\"meets_br1_recall\"]),\n        \"br2_fpr\": bool(metadata[\"test_metrics\"][\"meets_br2_fpr\"]),\n        \"br3_latency\": bool(mean_latency < 50),\n    },\n}\nrun_path = Path(\"ml/data/final_model_run.json\")\nrun_path.write_text(json.dumps(finalist_report, ensure_ascii=False, indent=2), encoding=\"utf-8\")\nprint(f\"Сохранено: {run_path} ({run_path.stat().st_size} байт)\")"),
        ("code", "# Сохранённые графики оценки (ROC, PR, матрица ошибок)\nfor plot_path in metadata['artifacts']['plots'].values():\n    display(Image(filename=plot_path))"),
        ("markdown", "## Выводы и ограничения\n- На holdout модель выполняет BR-1 (Recall ≥ 0.85) и BR-2 (FPR < 0.15) при пороге, выбранном на validation; test не участвовал в выборе порога.\n- Потери Recall сосредоточены в TWF: 4 из 6 FN при recall по режиму 0.60; оставшиеся 2 пропуска не размечены по режиму, HDF/PWF/OSF/RNF распознаны полностью.\n- Порог 2.56e-05 прижат к нулю, потому что HGB выдаёт резкие вероятности: у уверенных норм они порядка 1e-06. Для решения «отказ / норма» это эквивалентно «вероятность заметно выше нуля», но градация риска по доле порога (warning = 0.5 × порог) вырождается.\n- Измеренная здесь латентность одиночного запроса включает препроцессинг признаков и потому выше, чем forward-only значение `inference_latency_ms` в `metadata_v2.json`; обе величины на два порядка ниже BR-3 (< 50 мс). В проде к ним добавляются сетевые и очередевые задержки, которых здесь нет."),
    ],
}


if __name__ == "__main__":
    for path_str, cells in NOTEBOOKS.items():
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_notebook(cells), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Создан ноутбук: {path}")