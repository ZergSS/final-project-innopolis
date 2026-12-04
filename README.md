# AI4I Predictive Maintenance — Система предиктивного обслуживания промышленного оборудования

End-to-end ML-платформа для прогнозирования отказов промышленного оборудования в реальном времени по телеметрии датчиков (на базе датасета **AI4I 2020 Predictive Maintenance Dataset**).

## Ключевые показатели системы

| Требование / Метрика | Целевое значение | Фактическое значение (test) | Статус |
|---|---|---|---|
| **BR-1: Recall (полнота выявления отказов)** | $\ge 0.85$ | **0.858** (порог `0.70`) | Выполнено |
| **BR-2: FPR (доля ложных тревог)** | $< 0.15$ | **0.047** | Выполнено |
| **BR-3: Время инференса (одиночный запрос)** | $< 50\text{ мс}$ | **~0.93 мс** | Выполнено |
| **ROC-AUC / PR-AUC** | — | **0.966 / 0.640** | — |

## Архитектура и структура репозитория

```text
ai4i-predictive-maintenance/
├── app/                # Асинхронный FastAPI backend, ORM SQLAlchemy 2.0, Kafka Producer/Consumer
├── ml/                 # ML-ядро: препроцессинг (анти-leakage), PyTorch MLP, baseline, CV, оценка ошибок
├── etl/                # Пайплайны загрузки, очистки и генерации признаков
├── sql/                # Многослойное хранилище PostgreSQL (raw -> cleaned -> features -> enriched)
├── feature_store/      # Online Feature Store на базе Redis + обогащение нормативов (Web Scraping)
├── notebooks/          # Воспроизводимые ноутбуки: EDA (01), Baseline (02), Эксперименты (03), Финал (04)
├── docs/               # Спецификация требований, архитектурная диаграмма, план экспериментов и A/B-теста
├── tests/              # Unit- и интеграционные тесты (pytest + pytest-asyncio + pytest-cov)
└── docker-compose.yml  # Полный стек: PostgreSQL 16, Redis 7, Redpanda, Kafka UI, FastAPI, Gradio UI, Simulator

## Быстрый старт
### 1. Локальный запуск в виртуальном окружении (uv)

```bash
cp .env.example .env
uv sync
uv run python -m ml.train
uv run pytest --cov=app --cov=ml --cov=etl --cov=feature_store
```

### 2. Запуск в Docker-контейнере

```bash
cp .env.example .env
uv export --no-hashes -o requirements.txt
docker compose up -d --build
```
После запуска сервисов доступны:

 - FastAPI Swagger UI: http://localhost:8000/docs

 - Health / Readiness: http://localhost:8000/healthz, http://localhost:8000/readyz

 - Gradio Dashboard: http://localhost:7860

 - Kafka UI (Redpanda): http://localhost:8085

 ---

### Проверка покрытия

Убедитесь, что в `.venv` установлены пакеты для тестов и зависимостей (`uv add --dev pytest pytest-asyncio pytest-cov aiosqlite httpx` и `uv add redis`), а затем выполните:

```bash
uv run pytest --cov=app --cov=ml --cov=etl --cov=feature_store --cov-report=term-missing
```