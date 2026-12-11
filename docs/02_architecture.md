# 02. Проектирование архитектуры решения

**Проект:** AI4I Predictive Maintenance — система предиктивного обслуживания промышленного оборудования  
**Документ:** архитектурная диаграмма, описание компонентов, технологический стек, потоки данных  
**Раздел:** 1.2 «Проектирование архитектуры решения» (5 баллов)

Актуальная архитектурная схема приведена в Mermaid ниже.

---

## 1. Обзор решения

Система реализует полный контур MLOps для задачи предиктивного обслуживания:

```text
источник данных → хранение (слои) → подготовка признаков → обучение модели
→ реестр моделей → сервинг (REST API) → потребители (UI, алерты)
                          ↑
                 метрики и ручное сопровождение
```

Архитектура построена по принципам:
- **слабая связанность** — UI, симулятор и API — отдельные Compose-сервисы; Kafka Producer и Consumer
  работают внутри API-контейнера, а компоненты общаются через Kafka, HTTP и БД;
- **stateless-сервинг** — API не хранит состояние, масштабируется горизонтально;
- **воспроизводимость** — фиксированные seed, версионированные артефакты и метаданные;
- **отказоустойчивость** — graceful degradation при недоступности БД/Kafka.

---

## 2. Архитектурная диаграмма

### 2.1 Схема (Mermaid)

```mermaid
flowchart TB
    subgraph SRC["1. Источники данных"]
        CSV["AI4I 2020 CSV<br/>10 000 записей<br/>ml/data/ai4i2020.csv"]
        SIM["Симулятор парка станков<br/>simulator/worker.py<br/>10 станков, шаг 2 с"]
        SENS["Реальные датчики<br/>(промышленный контур)"]
    end

    subgraph STG["2. Хранилища данных (PostgreSQL 16)"]
        RAW["raw.ai4i_raw<br/>исходные данные"]
        CLN["cleaned.ai4i_clean<br/>очищенные данные"]
        FEA["features.ai4i_features<br/>признаки для ML (5+)"]
        ENR["enriched.*<br/>вычисляемые признаки"]
        OPS["Операционные таблицы<br/>equipment / telemetry / predictions"]
    end

    subgraph ONLINE["3. Online Feature Store"]
        REDIS["Redis<br/>снимок телеметрии и прогноза<br/>запись после /telemetry<br/>чтение GET /feature-store/{id}"]
    end

    subgraph PROC["4. Компоненты обработки данных"]
        ETL["ETL-пайплайн<br/>raw → clean → features"]
        KAFKA["Kafka / Redpanda<br/>topic: telemetry.raw<br/>topic: alerts.critical"]
        PROD["Producer симулятора<br/>партиционирование по equipment_id<br/>retries, async send"]
    end

    subgraph MLC["5. ML-компоненты: обучение"]
        FEAT["FeatureTransformer<br/>ordinal Type + StandardScaler<br/>9 признаков, fit только на train"]
        TRAIN["Финалист HGB<br/>ml/experiments.py --tune<br/>HistGradientBoosting + Optuna"]
        EXP["Скрининг 7 семейств<br/>5-fold PR-AUC + shortlist<br/>«лучший минус std»"]
        EVAL["Оценка модели<br/>ROC-AUC, PR-AUC, F1,<br/>Recall, FPR, анализ ошибок"]
        REG["Реестр моделей<br/>ml/models/: model_v1.joblib,<br/>transformer_v1.joblib, metadata_v1.json"]
    end

    subgraph SERVE["6. API-сервис (Compose service api)"]
        API["FastAPI (async)<br/>app/main.py<br/>/predict, /telemetry/batch,<br/>/equipment, /model/info, /model/reload"]
        INF["InferenceService<br/>ml/inference.py<br/>run_in_executor (не блокирует loop)"]
        KBUS["KafkaEventBus<br/>app/kafka_bus.py<br/>Producer alerts + background Consumer"]
        HC["Health/readiness<br/>/healthz, /readyz"]
    end

    subgraph CONSUMERS["7. Потребители"]
        UI["UI дашборд<br/>ui/app.py<br/>мониторинг парка + форма прогноза"]
        ALERT["Алерты об отказах<br/>alerts.critical"]
        CRU["Служба механиков<br/>(ремонт по состоянию)"]
    end

    subgraph MON["8. Мониторинг и сопровождение"]
        LOG["Структурированное логирование"]
        METR["Метрики качества модели<br/>/model/info"]
    end

    CSV --> ETL
    SIM --> PROD
    SENS --> KAFKA
    PROD --> KAFKA
    KAFKA -->|telemetry.raw| KBUS
    KBUS -->|alerts.critical| KAFKA

    ETL --> RAW
    RAW --> CLN
    CLN --> FEA
    FEA --> ENR

    KBUS --> INF
    INF --> KBUS
    KBUS --> OPS
    OPS --> FEA
    FEA --> FEAT
    FEAT --> TRAIN
    EXP --> TRAIN
    TRAIN --> EVAL
    EVAL --> REG

    REG --> INF
    API --> INF
    API -->|запись после /telemetry| REDIS
    REDIS -->|GET /feature-store/{id}| API
    INF --> API
    API --> OPS
    API --> HC

    API --> UI
    KAFKA --> ALERT
    ALERT --> CRU
    UI --> CRU

    API --> LOG
    REG --> METR
```

### 2.2 Слои данных

| Слой | Назначение | Таблица | Блок аттестации |
|---|---|---|---|
| **Raw** | Исходные данные «как есть», без изменений | `raw.ai4i_raw` | 2.2 |
| **Cleaned** | Очистка: пропуски, дубликаты, выбросы, маппинг категорий | `cleaned.ai4i_clean` | 2.2 |
| **Features** | Подготовленные признаки для ML (5+) | `features.ai4i_features` | 2.2 |
| **Enriched** | Обогащение вычисляемыми признаками | `enriched.ai4i_enriched` | 2.2 (доп.) |
| **Operational** | Операционные данные сервиса | `equipment`, `telemetry`, `predictions` | 5.1 |

---

## 3. Описание компонентов

### 3.1 Источники данных

| Компонент | Файл | Назначение |
|---|---|---|
| Датасет AI4I 2020 | `ml/data/ai4i2020.csv` | 10 000 записей, 6 входных признаков (9 после feature engineering), целевая `Machine failure` (3.39% отказов) |
| Загрузчик датасета | [`ml/download_data.py`](../ml/download_data.py) | Автоматическая загрузка/генерация при отсутствии файла |
| Симулятор парка | [`simulator/worker.py`](../simulator/worker.py) | 10 станков, физика Ornstein–Uhlenbeck + износ инструмента, инъекция аномалий |
| Реальные датчики | — | Промышленный контур (целевая интеграция) |

### 3.2 Хранилища данных

| Компонент | Технология | Назначение |
|---|---|---|
| OLTP-хранилище | **PostgreSQL 16** | Слои raw/cleaned/features/enriched + операционные таблицы |
| ORM | **SQLAlchemy 2.0 (asyncio)** + `asyncpg` | Асинхронный доступ к данным |
| Миграции | **Alembic** | Версионирование схемы БД |
| Online store | **Redis** | Хранит последний вектор телеметрии и результат прогноза; чтение доступно через отдельный endpoint |

`POST /api/v1/predict` и `POST /api/v1/telemetry` передают признаки в модель из входного
payload; эти маршруты не читают Redis. После сохранения `/telemetry` API записывает снимок
телеметрии и результата в Redis. Он читается отдельно через
`GET /api/v1/feature-store/{equipment_id}`. Метод `materialize_from_postgres()` для
PostgreSQL → Redis реализован, но автоматически не запускается и в текущем API-потоке не вызывается.

### 3.3 Потоковая обработка

| Компонент | Файл | Назначение |
|---|---|---|
| Брокер | **Kafka / Redpanda** + `kafka-ui` | Топики `telemetry.raw`, `alerts.critical` |
| Producer | [`simulator/worker.py`](../simulator/worker.py) | Асинхронная отправка, партиционирование по `equipment_id` |
| Consumer | [`app/kafka_bus.py`](../app/kafka_bus.py) | Consumer group, инференс, запись в БД, ручной commit offset; запускается в фоне из FastAPI lifespan |

**Ключевое требование:** offset коммитится **только после** успешной записи в БД
(`enable_auto_commit=False` + `await consumer.commit()` после `session.commit()`).
Producer алертов и Consumer телеметрии входят в `KafkaEventBus` внутри процесса и контейнера
`api`; отдельного Compose-сервиса для них нет. Поэтому они запускаются и масштабируются
вместе с FastAPI.

### 3.4 ML-компоненты (обучение и оценка)

| Компонент | Файл | Назначение |
|---|---|---|
| Препроцессинг | [`ml/features.py`](../ml/features.py) | `FeatureTransformer`: ordinal encoding `Type`, `StandardScaler` (fit только на train), 9 признаков |
| Модель serving | [`ml/experiments.py`](../ml/experiments.py) | `HistGradientBoostingClassifier` в `Pipeline` с `FeatureTransformer`; артефакт `model_v1.joblib` |
| Обучение | [`ml/experiments.py`](../ml/experiments.py) | Скрининг 7 семейств, shortlist «лучший минус std», Optuna на train, порог на validation при FPR < 0.15, holdout один раз |
| Оценка | [`ml/evaluate.py`](../ml/evaluate.py) | ROC-AUC, PR-AUC, F1, кривые ROC/PR, анализ ошибок и ДИ (bootstrap) |
| Baseline | [`ml/model.py`](../ml/model.py), [`ml/dataset.py`](../ml/dataset.py), [`ml/train.py`](../ml/train.py) | PyTorch MLP `BinaryClassifier` + `BCEWithLogitsLoss(pos_weight)`: воспроизводимый baseline, не обслуживается |
| Реестр моделей | `ml/models/` | `model_v1.joblib`, `transformer_v1.joblib`, `metadata_v1.json` (serving); `baseline_*` — PyTorch-baseline |
| Инференс | [`ml/inference.py`](../ml/inference.py) | `InferenceService`: загрузка артефактов, `predict`, `predict_proba` |

**ML-гигиена:** scaler обучается строго на train (анти-leakage); производные признаки не
используются, т.к. типы отказов в AI4I детерминированно связаны с признаками.

### 3.5 Сервинг модели (REST API)

| Компонент | Файл | Назначение |
|---|---|---|
| Приложение | [`app/main.py`](../app/main.py) | FastAPI, роутеры, CORS, lifespan, логирование |
| Kafka-фоновая обработка | [`app/kafka_bus.py`](../app/kafka_bus.py) | Producer и Consumer запускаются из FastAPI lifespan в том же `api`-контейнере |
| Схемы | [`app/schemas.py`](../app/schemas.py) | Pydantic v2, физические диапазоны датчиков, `model_validator` |
| CRUD | [`app/crud.py`](../app/crud.py) | Идемпотентная запись, выборки с индексами |
| Модели ORM | [`app/models.py`](../app/models.py) | `Equipment`, `Telemetry`, `PredictionRecord` |
| Конфигурация | [`app/config.py`](../app/config.py) | Pydantic Settings через `.env` |

**Эндпоинты:** `POST /equipment`, `GET /equipment`, `GET /equipment/{id}`,
`POST /telemetry/batch`, `GET /equipment/{id}/telemetry`, `POST /predict`,
`GET /equipment/{id}/predictions`, `GET /model/info`, `POST /model/reload`,
`GET /feature-store/{equipment_id}`, `GET /healthz`, `GET /readyz`.

**Неблокирующий инференс:** синхронный вызов `predict_proba` sklearn-модели выполняется через `loop.run_in_executor`,
что исключает блокировку event loop.

### 3.6 Потребители

| Компонент | Файл | Назначение |
|---|---|---|
| UI дашборд | [`ui/app.py`](../ui/app.py) | Дашборд парка, форма прогноза, история отказов (Streamlit) |
| Алерты | `alerts.critical` | Уведомление службы механиков при `predicted_label = 1` |

### 3.7 Мониторинг и сопровождение

| Компонент | Файл | Назначение |
|---|---|---|
| Обучение модели | [`ml/train.py`](../ml/train.py) | Запускается вручную; планировщик автоматического переобучения не настроен |
| Hot reload | `POST /api/v1/model/reload` | Перечитывание артефактов без остановки сервиса |
| Метрики модели | `GET /api/v1/model/info` | Версия, порог, метрики качества |
| Логирование | `app/main.py` | Единый формат логов с уровнем и источником |
| Health-пробы | `/healthz`, `/readyz` | Liveness/readiness для Docker и оркестратора |

---

## 4. Технологический стек

| Слой | Технологии |
|---|---|
| Язык | **Python 3.13** |
| ML | **scikit-learn** (serving: HistGradientBoosting), Optuna, pandas, numpy, joblib; **PyTorch** 2.x — только baseline |
| Backend | **FastAPI**, Uvicorn, **Pydantic v2**, pydantic-settings |
| БД | **PostgreSQL 16**, **SQLAlchemy 2.0 (asyncio)**, asyncpg, **Alembic** |
| Потоки | **Kafka / Redpanda**, `aiokafka`, kafka-ui |
| UI | **Streamlit**, httpx |
| Визуализация | matplotlib, plotly |
| Инфраструктура | **Docker**, **Docker Compose** |
| Менеджер зависимостей | **uv** (`pyproject.toml`, `requirements.txt`) |
| Тестирование | pytest, pytest-asyncio, pytest-cov, aiosqlite |

---

## 5. Основные потоки данных

### 5.1 Поток обучения (batch)

```text
ai4i2020.csv
  → ETL: raw.ai4i_raw → cleaned.ai4i_clean → features (PostgreSQL)
  → data/processed/clean.csv
  → Фиксированный split 64/16/20 (seed 42) + 5-fold CV на train
  → FeatureTransformer.fit(train)          # анти-leakage
  → Скрининг 7 семейств → shortlist «лучший минус std» → Optuna на train
  → HistGradientBoosting: обучение и выбор порога по BR-2 только на validation
  → Однократная оценка на holdout + gate 5×5 (диагностика, не блокирует)
  → Сохранение: model_v1.joblib, transformer_v1.joblib, metadata_v1.json
  → PyTorch-baseline: baseline_mlp.pt, baseline_transformer.joblib, baseline_metadata.json
```

ETL и обучение используют один `CLEAN_DATASET_PATH` из `ml/config.py`. Обучение
завершается ошибкой, если экспорт не создан.

### 5.2 Поток онлайн-инференса (real-time)

```text
Датчики / симулятор
  → Kafka topic telemetry.raw (key = equipment_id)
  → Consumer group (offset после записи в БД)
  → InferenceService.predict_one() в run_in_executor
  → Запись telemetry + predictions в PostgreSQL
  → Если predicted_label = 1 → alerts.critical → служба механиков
```

### 5.3 Поток синхронного запроса (REST)

```text
UI дашборд / внешний клиент
  → POST /api/v1/predict (валидация Pydantic, диапазоны датчиков)
  → InferenceService (run_in_executor)
  → вероятность отказа + бинарная метка + порог + версия модели
  → (опционально) сохранение телеметрии и прогноза в БД
```

### 5.4 Ручное обновление модели

```text
uv run python -m ml.train (ручное переобучение и сохранение артефактов)
  → POST /api/v1/model/reload (ручная перезагрузка артефактов)
```

Автоматический запуск переобучения по расписанию и автоматический контроль дрейфа не реализованы.

---

## 6. Ключевые архитектурные решения (ADR)

| ID | Решение | Обоснование | Альтернативы |
|---|---|---|---|
| ADR-1 | Базовый слой — только сырые признаки; производные — отдельным enriched-слоем | Типы отказов в AI4I детерминированы формулами от входов: производные считаются только из показаний датчиков (не из меток), иначе data leakage. После проверки H5 (+0.1046 PR-AUC) три физических признака входят в production-модель | Feature engineering из меток (утечка) |
| ADR-2 | Ordinal encoding для `Type` | Признак порядковый (L < M < H) | One-Hot (теряет порядок) |
| ADR-3 | Serving-модель — `HistGradientBoosting` в `Pipeline` с `FeatureTransformer` | Лучший CV PR-AUC среди нелинейных семейств после tuning (0.8971 ± 0.0309), быстрый CPU-инференс, нативные категории не требуют one-hot | RandomForest, LightGBM (в shortlist, медленнее сериализуются), MLP (baseline) |
| ADR-4 | Порог по бизнес-критерию, а не 0.5 | Асимметрия цены ошибок: FN дороже FP | Порог 0.5, оптимизация по F1 |
| ADR-5 | Инференс в `run_in_executor` | `predict_proba` синхронный — иначе блокировка event loop FastAPI | Отдельный inference-сервис |
| ADR-6 | Stateless API + артефакты на диске/volume | Горизонтальное масштабирование, простой hot reload | Встроенная БД, состояние в памяти |
| ADR-7 | Kafka вместо синхронного HTTP для потока | Буферизация и развязка по времени; consumer group распределяет партиции между API-репликами, но Consumer масштабируется вместе с API | Только REST |
| ADR-8 | Мультислойное хранение (raw/clean/features) | Прослеживаемость, воспроизводимость, повторная обработка | Единая таблица |

---

## 7. Нефункциональные аспекты архитектуры

| Аспект | Реализация |
|---|---|
| **Производительность** | Асинхронный FastAPI + asyncpg, целевой инференс < 50 мс, индексы `(equipment_id, timestamp)` |
| **Масштабируемость** | API можно запускать в нескольких репликах; Kafka распределяет партиции между ними, но Consumer не масштабируется отдельно от API |
| **Отказоустойчивость** | Graceful degradation при недоступности БД/Kafka, healthchecks в Docker |
| **Наблюдаемость** | Структурированные логи, `/healthz`, `/readyz`, `/model/info` |
| **Безопасность** | Валидация входных данных, параметризованные запросы ORM, конфигурация через `.env` |
| **Воспроизводимость** | seed=42, версионированные артефакты и метаданные, `pyproject.toml` и `requirements.txt` |

---

## 8. Развёртывание

Сервисы в [`docker-compose.yml`](../docker-compose.yml):

| Сервис | Образ / Dockerfile | Порт | Назначение |
|---|---|---|---|
| `db` | `postgres:16-alpine` | 5432 | Хранилище |
| `redis` | `redis:7-alpine` | 6379 | Online Feature Store |
| `redpanda` | `redpandadata/redpanda` | 19092 | Kafka-совместимый брокер |
| `kafka-ui` | `provectuslabs/kafka-ui` | 8085 | Веб-интерфейс брокера |
| `migrate` | `app/Dockerfile` | — | Одноразовый запуск миграций |
| `api` | `app/Dockerfile` | 8000 (fallback 8001) | FastAPI и фоновый Kafka Producer/Consumer в одном контейнере |
| `ui` | `ui/Dockerfile` | 7860 | Streamlit-интерфейс |
| `simulator` | `simulator/Dockerfile` | — | Генератор телеметрии |

Запуск: `docker compose up -d --build`

---

## 9. Связанные документы

- [`docs/01_requirements.md`](01_requirements.md) — требования и метрики
- [`docs/03_experiments_plan.md`](03_experiments_plan.md) — гипотезы и A/B-тест