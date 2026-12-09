# AI4I Predictive Maintenance — Система предиктивного обслуживания промышленного оборудования

End-to-end ML-платформа для прогнозирования отказов промышленного оборудования по телеметрии датчиков (датасет **AI4I 2020 Predictive Maintenance Dataset**, 10 000 записей, 3.39% отказов).

## Ключевые показатели системы

Метрики и критерий допуска берутся из `ml/models/metadata_v1.json`. Основная отчётная оценка —
5-fold стратифицированная CV, повторённая для seed 0–4; holdout seed 42 остаётся фиксированным
набором публикационной оценки.

| Метрика CV | Среднее ± std | Дополнительный результат |
|---|---:|---|
| PR-AUC | **0.6914 ± 0.0270** | |
| Recall | **0.8962 ± 0.0087** | минимум по фолдам: **0.8235** |
| FPR | **0.0997 ± 0.0029** | |
| Критерий допуска | **не выполнен** | 2 из 25 фолдов проходят одновременно нижнюю границу 95% CI recall ≥ 0.85 и FPR ≤ 0.10 (требуется ≥ 5) |

На фиксированном holdout (порог `0.535`) Recall = **0.8971** (95% ДИ 0.8024–0.9492),
FPR = **0.0921**, latency = **0.161 мс** (CPU), ROC-AUC / PR-AUC = **0.9702 / 0.6590**.
Порог каждого CV-фолда выбирается только на его validation-части; holdout не используется
для настройки. Полный протокол и ограничения — в [`docs/04_model_evaluation.md`](docs/04_model_evaluation.md).

## Архитектура и структура репозитория

```text
ai4i-predictive-maintenance/
├── app/                # FastAPI backend; Kafka Producer/Consumer работают в фоне в том же API-сервисе
├── ml/                 # ML-ядро: download_data, features (анти-leakage), model, train, evaluate, inference
├── etl/                # Пайплайны загрузки, очистки и генерации признаков
├── sql/                # Многослойное хранилище PostgreSQL (raw -> cleaned -> features -> enriched)
├── feature_store/      # Redis-снимки и отдельное чтение признаков; текущий inference напрямую Redis не читает
├── simulator/          # Симулятор потока телеметрии в Kafka
├── ui/                 # Streamlit-интерфейс оператора (вероятность отказа, уровень риска, история)
├── notebooks/          # Воспроизводимые ноутбуки: EDA (01), Baseline (02), Эксперименты (03), Финал (04)
├── docs/               # Требования, архитектура, план экспериментов и A/B-теста, оценка модели
├── tests/              # Unit- и интеграционные тесты (pytest + pytest-asyncio + pytest-cov)
└── docker-compose.yml  # Полный стек: PostgreSQL 16, Redis 7, Redpanda, Kafka UI, FastAPI, Streamlit UI, Simulator
```

## Быстрый старт

### 1. Локальный запуск в виртуальном окружении (uv)

```bash
cp .env.example .env
uv sync --locked
uv run python -m ml.download_data      # скачивает AI4I 2020 и проверяет схему
docker compose up -d db
uv run python -m etl.load_raw --csv ml/data/ai4i2020.csv
uv run python -m etl.clean             # пишет data/processed/clean.csv
uv run python -m ml.train --seed 0 --splits 5  # 5 повторов 5-fold CV + фиксированный holdout
uv run pytest --cov=app --cov=ml --cov=etl --cov=feature_store
```

### ETL и источник обучения

`etl.clean` читает `raw.ai4i_raw`, удаляет дубликаты и нефизичные значения, обновляет
SQL-слои и экспортирует результат в `data/processed/clean.csv`. `ml.train` читает этот
же файл через общий путь `CLEAN_DATASET_PATH` из `ml/config.py`; если ETL-файл отсутствует,
обучение завершается с ошибкой и инструкцией запустить ETL. Число прочитанных строк
сохраняется в metadata модели как `dataset_rows`. Версия исходного набора фиксируется
каноническим SHA-256 и числом строк в `ml/data/dataset_manifest.json`; сами CSV остаются
вне Git.

`--seed` задаёт начальный seed повторов CV, а `--splits` — количество независимых 5-fold
прогонов. Для каждого seed сохраняется `ml/models/metrics_seed{N}.json`. В каждом внешнем
фолде порог выбирается только по внутренней validation-части; внешние test-фолды используются
только для оценки. После CV модель для публикации переобучается на неизменном разбиении
64/16/20 с `HOLDOUT_SEED=42`.

Запуск сервиса:

```bash
uv run uvicorn app.main:app --port 8000
```

### 2. Запуск в Docker

```bash
cp .env.example .env
uv export --format requirements-txt --no-dev --no-hashes -o requirements.txt
docker compose up -d --build
```

После запуска сервисов доступны:

 - FastAPI Swagger UI: http://localhost:8001/docs
 - Health / Readiness: http://localhost:8001/healthz, http://localhost:8001/readyz
 - Streamlit Dashboard: http://localhost:7860
 - Kafka UI (Redpanda): http://localhost:8085

The host API port is controlled by `API_PORT` (`8000` in `.env.example`; Compose falls back
to `8001` when the variable is unset).

---

### Проверка покрытия

```bash
uv run pytest --cov=app --cov=ml --cov=etl --cov=feature_store --cov-report=term-missing --cov-fail-under=60
```

## Ограничения

Данные AI4I синтетические: метки отказов сгенерированы детерминированными правилами от `torque × wear` и разницы температур, поэтому модель в значительной части восстанавливает известную функцию, а не открывает новую закономерность. Перенос на реальное оборудование не проверялся; тест содержит 68 отказов, что даёт полуширину доверительного интервала для recall около 7 п.п.
