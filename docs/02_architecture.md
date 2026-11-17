# 02. Проектирование архитектуры решения

**Проект:** AI4I Predictive Maintenance — система предиктивного обслуживания промышленного оборудования
**Документ:** архитектурная диаграмма, описание компонентов, технологический стек, потоки данных
**Блок аттестации:** 1.2 «Проектирование архитектуры решения» (5 баллов)

Диаграмма: [`docs/architecture.png`](architecture.png)

---

## 1. Обзор решения

Система реализует полный контур MLOps для задачи предиктивного обслуживания:

```text
источник данных → хранение (слои) → подготовка признаков → обучение модели
→ реестр моделей → сервинг (REST API) → потребители (UI, алерты)
                          ↑
            мониторинг, drift-контроль, непрерывное обучение (CT)
```

Архитектура построена по принципам:
- **слабая связанность** — ML-ядро, API, UI и симулятор независимы и общаются через контракты;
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
        SIM["Симулятор парка станков<br/>simulator/worker.py<br/>10 станков, шаг 2 мин"]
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
        REDIS["Redis<br/>материализация признаков<br/>Python API чтения"]
    end

    subgraph PROC["4. Компоненты обработки данных"]
        ETL["ETL-пайплайн<br/>raw → clean → features"]
        KAFKA["Kafka / Redpanda<br/>topic: telemetry.raw<br/>topic: alerts.critical"]
        PROD["Producer<br/>партиционирование по equipment_id<br/>retries, async send"]
        CONS["Consumer group<br/>offset после записи в БД"]
    end

    subgraph MLC["5. ML-компоненты: обучение"]
        FEAT["FeatureTransformer<br/>ordinal Type + StandardScaler<br/>(fit только на train)"]
        TRAIN["Обучение PyTorch MLP<br/>ml/train.py<br/>BCEWithLogitsLoss + pos_weight"]
        EXP["Эксперименты и baseline<br/>CV + подбор гиперпараметров"]
        EVAL["Оценка модели<br/>ROC-AUC, PR-AUC, F1,<br/>Recall, FPR, анализ ошибок"]
        REG["Реестр моделей<br/>ml/models/: model_v1.pt,<br/>transformer_v1.joblib, metadata_v1.json"]
    end

    subgraph SERVE["6. API для сервинга модели"]
        API["FastAPI (async)<br/>app/main.py<br/>/predict, /telemetry/batch,<br/>/equipment, /model/info, /model/reload"]
        INF["InferenceService<br/>ml/inference.py<br/>run_in_executor (не блокирует loop)"]
        HC["Health/readiness<br/>/healthz, /readyz"]
    end

    subgraph CONSUMERS["7. Потребители"]
        UI["Gradio UI<br/>ui/app.py<br/>дашборд + форма прогноза"]
        ALERT["Алерты об отказах<br/>alerts.critical"]
        CRU["Служба механиков<br/>(ремонт по состоянию)"]
    end

    subgraph MON["8. Мониторинг и непрерывное обучение"]
        AIR["Airflow<br/>CT-DAG (еженедельно)<br/>check → retrain → hot reload"]
        DRIFT["Data Drift контроль"]
        LOG["Структурированное логирование"]
        METR["Метрики качества модели<br/>/model/info"]
    end

    CSV --> ETL
    SIM --> PROD
    SENS --> KAFKA
    PROD --> KAFKA
    KAFKA --> CONS

    ETL --> RAW
    RAW --> CLN
    CLN --> FEA
    FEA --> ENR

    CONS --> OPS
    CONS --> INF
    OPS --> FEA
    FEA --> REDIS

    FEA --> FEAT
    FEAT --> TRAIN
    EXP --> TRAIN
    TRAIN --> EVAL
    EVAL --> REG

    REG --> INF
    API --> INF
    REDIS --> INF
    INF --> API
    API --> OPS
    API --> HC

    API --> UI
    API --> ALERT
    ALERT --> CRU
    UI --> CRU

    AIR --> TRAIN
    AIR --> DRIFT
    DRIFT --> AIR
    AIR --> API
    API --> LOG
    REG --> METR
```

### 2.2 Слои данных

| Слой | Назначение | Таблица | Блок аттестации |
|---|---|---|---|
| **Raw** | Исходные данные «как есть», без изменений | `raw.ai4i_raw` | 2.2 (2 б.) |
| **Cleaned** | Очистка: пропуски, дубликаты, выбросы, маппинг категорий | `cleaned.ai4i_clean` | 2.2 (3 б.) |
| **Features** | Подготовленные признаки для ML (5+) | `features.ai4i_features` | 2.2 (5 б.) |
| **Enriched** | Обогащение вычисляемыми признаками | `enriched.ai4i_enriched` | 2.2 (доп.) |
| **Operational** | Операционные данные сервиса | `equipment`, `telemetry`, `predictions` | 5.1 |

---

## 3. Описание компонентов

### 3.1 Источники данных

| Компонент | Файл | Назначение |
|---|---|---|
| Датасет AI4I 2020 | `ml/data/ai4i2020.csv` | 10 000 записей, 6 признаков, целевая `Machine failure` (3.39% отказов) |
| Загрузчик датасета | [`ml/download_data.py`](../ml/download_data.py) | Автоматическая загрузка/генерация при отсутствии файла |
| Симулятор парка | [`simulator/worker.py`](../simulator/worker.py) | 10 станков, физика Ornstein–Uhlenbeck + износ инструмента, инъекция аномалий |
| Реальные датчики | — | Промышленный контур (целевая интеграция) |

### 3.2 Хранилища данных

| Компонент | Технология | Назначение |
|---|---|---|
| OLTP-хранилище | **PostgreSQL 16** | Слои raw/cleaned/features/enriched + операционные таблицы |
| ORM | **SQLAlchemy 2.0 (asyncio)** + `asyncpg` | Асинхронный доступ к данным |
| Миграции | **Alembic** | Версионирование схемы БД |
| Online store | **Redis** | Материализация признаков для низколатентного чтения |

### 3.3 Потоковая обработка

| Компонент | Файл | Назначение |
|---|---|---|
| Брокер | **Kafka / Redpanda** + `kafka-ui` | Топики `telemetry.raw`, `alerts.critical` |
| Producer | [`simulator/worker.py`](../simulator/worker.py) | Асинхронная отправка, партиционирование по `equipment_id` |
| Consumer | [`app/kafka_bus.py`](../app/kafka_bus.py) | Consumer group, инференс, запись в БД, ручной commit offset |

**Ключевое требование:** offset коммитится **только после** успешной записи в БД
(`enable_auto_commit=False` + `await consumer.commit()` после `session.commit()`).

### 3.4 ML-компоненты (обучение и оценка)

| Компонент | Файл | Назначение |
|---|---|---|
| Препроцессинг | [`ml/features.py`](../ml/features.py) | `FeatureTransformer`: ordinal encoding `Type`, `StandardScaler` (fit только на train) |
| Датасет | [`ml/dataset.py`](../ml/dataset.py) | PyTorch `Dataset`/`DataLoader` |
| Архитектура | [`ml/model.py`](../ml/model.py) | MLP `BinaryClassifier`, возвращает логиты |
| Обучение | [`ml/train.py`](../ml/train.py) | Stratified split, `pos_weight`, early stopping, подбор порога, сохранение артефактов |
| Оценка | [`ml/evaluate.py`](../ml/evaluate.py) | ROC-AUC, PR-AUC, F1, кривые ROC/PR, анализ ошибок |
| Реестр моделей | `ml/models/` | `model_v1.pt`, `transformer_v1.joblib`, `metadata_v1.json` |
| Инференс | [`ml/inference.py`](../ml/inference.py) | `InferenceService`: загрузка артефактов, `predict`, `predict_proba` |

**ML-гигиена:** scaler обучается строго на train (анти-leakage); производные признаки не
используются, т.к. типы отказов в AI4I детерминированно связаны с признаками.

### 3.5 Сервинг модели (REST API)

| Компонент | Файл | Назначение |
|---|---|---|
| Приложение | [`app/main.py`](../app/main.py) | FastAPI, роутеры, CORS, lifespan, логирование |
| Схемы | [`app/schemas.py`](../app/schemas.py) | Pydantic v2, физические диапазоны датчиков, `model_validator` |
| CRUD | [`app/crud.py`](../app/crud.py) | Идемпотентная запись, выборки с индексами |
| Модели ORM | [`app/models.py`](../app/models.py) | `Equipment`, `Telemetry`, `PredictionRecord` |
| Конфигурация | [`app/config.py`](../app/config.py) | Pydantic Settings через `.env` |

**Эндпоинты:** `POST /equipment`, `GET /equipment`, `GET /equipment/{id}`,
`POST /telemetry/batch`, `GET /equipment/{id}/telemetry`, `POST /predict`,
`GET /equipment/{id}/predictions`, `GET /model/info`, `POST /model/reload`,
`GET /healthz`, `GET /readyz`.

**Неблокирующий инференс:** PyTorch-вызов выполняется через `loop.run_in_executor`,
что исключает блокировку event loop.

### 3.6 Потребители

| Компонент | Файл | Назначение |
|---|---|---|
| Gradio UI | [`ui/app.py`](../ui/app.py) | Дашборд парка, форма прогноза, история отказов |
| Алерты | `alerts.critical` | Уведомление службы механиков при `predicted_label = 1` |

### 3.7 Мониторинг и непрерывное обучение

| Компонент | Файл | Назначение |
|---|---|---|
| Airflow CT-DAG | [`airflow/dags/predictive_maintenance_ct_dag.py`](../airflow/dags/predictive_maintenance_ct_dag.py) | `check_telemetry_volume → retrain_pytorch_model → hot_reload_model_in_api`, расписание еженедельно |
| Hot reload | `POST /api/v1/model/reload` | Перечитывание артефактов без остановки сервиса |
| Метрики модели | `GET /api/v1/model/info` | Версия, порог, метрики качества |
| Логирование | `app/main.py` | Единый формат логов с уровнем и источником |
| Health-пробы | `/healthz`, `/readyz` | Liveness/readiness для Docker и оркестратора |

---

## 4. Технологический стек

| Слой | Технологии |
|---|---|
| Язык | **Python 3.13** |
| ML | **PyTorch** 2.x, **scikit-learn**, pandas, numpy, joblib |
| Backend | **FastAPI**, Uvicorn, **Pydantic v2**, pydantic-settings |
| БД | **PostgreSQL 16**, **SQLAlchemy 2.0 (asyncio)**, asyncpg, **Alembic** |
| Потоки | **Kafka / Redpanda**, `aiokafka`, kafka-ui |
| Оркестрация ML | **Apache Airflow** |
| UI | **Gradio**, httpx |
| Визуализация | matplotlib, plotly |
| Инфраструктура | **Docker**, **Docker Compose** |
| Менеджер зависимостей | **uv** (`pyproject.toml`) |
| Тестирование | pytest, pytest-asyncio, pytest-cov, aiosqlite |

---

## 5. Основные потоки данных

### 5.1 Поток обучения (batch)

```text
ai4i2020.csv
  → ETL: raw → cleaned → features (PostgreSQL)
  → FeatureTransformer.fit(train)          # анти-leakage
  → Stratified split: train / val / test
  → PyTorch MLP + BCEWithLogitsLoss(pos_weight)
  → Early stopping по val_loss
  → Подбор порога по бизнес-критерию (Recall ≥ 0.85, FPR < 0.15)
  → Оценка: ROC-AUC, PR-AUC, F1, Recall, FPR, анализ ошибок
  → Сохранение: model_v1.pt, transformer_v1.joblib, metadata_v1.json
```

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
Gradio UI / внешний клиент
  → POST /api/v1/predict (валидация Pydantic, диапазоны датчиков)
  → InferenceService (run_in_executor)
  → вероятность отказа + бинарная метка + порог + версия модели
  → (опционально) сохранение телеметрии и прогноза в БД
```

### 5.4 Поток непрерывного обучения (CT)

```text
Airflow DAG (еженедельно)
  → check_telemetry_volume (проверка объёма данных)
  → retrain_pytorch_model (переобучение)
  → hot_reload_model_in_api (POST /model/reload)
  → сервис начинает использовать новые веса без простоя
```

---

## 6. Ключевые архитектурные решения (ADR)

| ID | Решение | Обоснование | Альтернативы |
|---|---|---|---|
| ADR-1 | Только сырые признаки, без производных | Типы отказов в AI4I детерминированы формулами → производные признаки дают data leakage | Feature engineering с риском иллюзорных метрик |
| ADR-2 | Ordinal encoding для `Type` | Признак порядковый (L < M < H) | One-Hot (теряет порядок) |
| ADR-3 | `BCEWithLogitsLoss` + `pos_weight` | Численная устойчивость + компенсация дисбаланса 3.39% | Focal Loss, oversampling |
| ADR-4 | Порог по бизнес-критерию, а не 0.5 | Асимметрия цены ошибок: FN дороже FP | Порог 0.5, оптимизация по F1 |
| ADR-5 | Инференс в `run_in_executor` | PyTorch синхронный — иначе блокировка event loop FastAPI | Отдельный inference-сервис |
| ADR-6 | Stateless API + артефакты на диске/volume | Горизонтальное масштабирование, простой hot reload | Встроенная БД, состояние в памяти |
| ADR-7 | Kafka вместо синхронного HTTP для потока | Буферизация, развязка по времени, масштабирование consumer'ов | Только REST |
| ADR-8 | Мультислойное хранение (raw/clean/features) | Прослеживаемость, воспроизводимость, повторная обработка | Единая таблица |

---

## 7. Нефункциональные аспекты архитектуры

| Аспект | Реализация |
|---|---|
| **Производительность** | Асинхронный FastAPI + asyncpg, инференс 0.93 мс, индексы `(equipment_id, timestamp)` |
| **Масштабируемость** | Stateless API, consumer group Kafka, горизонтальное масштабирование |
| **Отказоустойчивость** | Graceful degradation при недоступности БД/Kafka, healthchecks в Docker |
| **Наблюдаемость** | Структурированные логи, `/healthz`, `/readyz`, `/model/info` |
| **Безопасность** | Валидация входных данных, параметризованные запросы ORM, конфигурация через `.env` |
| **Воспроизводимость** | seed=42, версионированные артефакты и метаданные, `pyproject.toml`/lock-файл |

---

## 8. Развёртывание

Сервисы в [`docker-compose.yml`](../docker-compose.yml):

| Сервис | Образ / Dockerfile | Порт | Назначение |
|---|---|---|---|
| `db` | `postgres:16-alpine` | 5432 | Хранилище |
| `redpanda` | `redpandadata/redpanda` | 19092, 9644 | Kafka-совместимый брокер |
| `kafka-ui` | `provectuslabs/kafka-ui` | 8080 | Веб-интерфейс брокера |
| `api` | `app/Dockerfile` | 8001→8000 | FastAPI-бэкенд |
| `ui` | `ui/Dockerfile` | 7860 | Gradio-интерфейс |
| `simulator` | `simulator/Dockerfile` | — | Генератор телеметрии |
| `airflow` | `apache/airflow:2.10.4` | 8085→8080 | CT-пайплайн |

Запуск: `docker compose up -d --build`

---

## 9. Связанные документы

- [`docs/01_requirements.md`](01_requirements.md) — требования и метрики
- [`docs/03_experiments_plan.md`](03_experiments_plan.md) — гипотезы и A/B-тест
- [`docs/architecture.png`](architecture.png) — архитектурная диаграмма (изображение)
- [`Архитектура.md`](../Архитектура.md) — исходное описание архитектуры
