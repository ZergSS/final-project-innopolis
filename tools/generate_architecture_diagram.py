"""Генерация архитектурной диаграммы проекта в PNG.

Создаёт ``docs/architecture.png`` — схему компонентов системы предиктивного
обслуживания с потоками данных между слоями.

Запуск:
    .venv/bin/python tools/generate_architecture_diagram.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUT_PATH: Path = Path(__file__).resolve().parent.parent / "docs" / "architecture.png"

# Палитра по слоям
C_SRC: str = "#2E7D32"      # источники данных
C_STREAM: str = "#C62828"   # потоковая обработка
C_STORE: str = "#1565C0"    # хранилища
C_ML: str = "#6A1B9A"       # ML-компоненты
C_SERVE: str = "#EF6C00"    # сервинг
C_CONSUMER: str = "#00838F"  # потребители и мониторинг
C_ARROW: str = "#37474F"


def draw_panel(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    color: str,
) -> None:
    """Рисует подложку логического слоя с заголовком."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.4,rounding_size=1.4",
            linewidth=1.8,
            edgecolor=color,
            facecolor=color,
            alpha=0.09,
            zorder=1,
        )
    )
    ax.text(
        x + 1.6,
        y + h - 1.9,
        title,
        fontsize=11.5,
        fontweight="bold",
        color=color,
        va="center",
        ha="left",
        zorder=6,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.92,
        },
    )


def draw_box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    color: str,
    fontsize: float = 9.0,
) -> tuple[float, float, float, float]:
    """Рисует компонент и возвращает его геометрию."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.28,rounding_size=0.9",
            linewidth=1.3,
            edgecolor=color,
            facecolor="white",
            zorder=3,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#1A1A1A",
        linespacing=1.4,
        zorder=4,
    )
    return (x, y, w, h)


def draw_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    rad: float = 0.0,
    color: str = C_ARROW,
    lw: float = 1.4,
) -> None:
    """Рисует стрелку потока данных."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=3,
            shrinkB=3,
            zorder=2,
        )
    )


def build_diagram() -> None:
    """Строит и сохраняет архитектурную диаграмму."""
    fig, ax = plt.subplots(figsize=(19, 13.5), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.axis("off")

    ax.set_title(
        "AI4I Predictive Maintenance — архитектура решения",
        fontsize=19,
        fontweight="bold",
        color="#102A43",
        pad=18,
    )

    # ---------- Слой 1: источники данных ----------
    draw_panel(ax, 2, 88.5, 96, 11, "1. Источники данных", C_SRC)
    b_csv = draw_box(
        ax, 5, 89.9, 26, 5.7,
        "AI4I 2020 CSV\n10 000 записей · 9 признаков\nml/data/ai4i2020.csv",
        C_SRC,
    )
    b_sim = draw_box(
        ax, 34.5, 89.9, 27, 5.7,
        "Симулятор парка станков\n10 станков · шаг 2 с\nsimulator/worker.py",
        C_SRC,
    )
    b_sens = draw_box(
        ax, 65, 89.9, 30, 5.7,
        "Реальные датчики\n(промышленный контур)\nтемпература · момент · износ",
        C_SRC,
    )

    # ---------- Слой 2: потоковая обработка ----------
    draw_panel(ax, 2, 74.5, 96, 11, "2. Потоковая обработка (Kafka / Redpanda)", C_STREAM)
    b_prod = draw_box(
        ax, 5, 75.9, 26, 5.7,
        "Producer\nasync send · retries\nkey = equipment_id",
        C_STREAM,
    )
    b_kafka = draw_box(
        ax, 34.5, 75.9, 27, 5.7,
        "Топики\ntelemetry.raw\nalerts.critical",
        C_STREAM,
    )
    b_cons = draw_box(
        ax, 65, 75.9, 30, 5.7,
        "Consumer group\noffset фиксируется\nПОСЛЕ записи в БД",
        C_STREAM,
    )

    # ---------- Слой 3: хранилища данных ----------
    draw_panel(ax, 2, 57.5, 96, 14, "3. Хранилища данных", C_STORE)
    b_layers = draw_box(
        ax, 5, 58.9, 30, 8.6,
        "PostgreSQL 16 · слои данных\n\nraw → cleaned → features → enriched\n(исходные · очищенные · признаки · обогащённые)",
        C_STORE,
        fontsize=8.8,
    )
    b_ops = draw_box(
        ax, 38.5, 58.9, 27, 8.6,
        "Операционные таблицы\n\nequipment · telemetry · predictions\nиндексы (equipment_id, timestamp)",
        C_STORE,
        fontsize=8.8,
    )
    b_redis = draw_box(
        ax, 69, 58.9, 26, 8.6,
        "Redis · Online Feature Store\n\nзапись после /telemetry\nчтение GET /feature-store/{id}",
        C_STORE,
        fontsize=8.8,
    )

    # ---------- Слой 4: ML-компоненты ----------
    draw_panel(ax, 2, 39.5, 96, 15, "4. ML-компоненты: подготовка и обучение", C_ML)
    b_etl = draw_box(
        ax, 5, 40.9, 20, 9.4,
        "ETL-пайплайн\n\nraw → clean\n→ features\n→ enriched",
        C_ML,
        fontsize=8.8,
    )
    b_feat = draw_box(
        ax, 28, 40.9, 20, 9.4,
        "FeatureTransformer\n\nordinal Type (L/M/H)\nStandardScaler\nfit только на train",
        C_ML,
        fontsize=8.8,
    )
    b_train = draw_box(
        ax, 51, 40.9, 20, 9.4,
        "Обучение финалиста\n\nHistGradientBoosting\nOptuna на shortlist\nпорог на validation",
        C_ML,
        fontsize=8.8,
    )
    b_eval = draw_box(
        ax, 74, 40.9, 21, 9.4,
        "Оценка модели\n\nROC-AUC · PR-AUC\nRecall · FPR · F1\nанализ ошибок",
        C_ML,
        fontsize=8.8,
    )

    # ---------- Слой 5: сервинг ----------
    draw_panel(ax, 2, 24.5, 96, 12, "5. Сервинг модели (REST API)", C_SERVE)
    b_reg = draw_box(
        ax, 5, 25.9, 24, 6.8,
        "Реестр моделей\nml/models/: model_v1.joblib ·\ntransformer_v1.joblib · metadata_v1.json",
        C_SERVE,
        fontsize=8.4,
    )
    b_inf = draw_box(
        ax, 32, 25.9, 27, 6.8,
        "InferenceService (ml/inference.py)\nrun_in_executor — не блокирует\nevent loop · цель < 50 мс",
        C_SERVE,
        fontsize=8.4,
    )
    b_api = draw_box(
        ax, 62, 25.9, 33, 6.8,
        "FastAPI (async) · app/main.py\n/predict · /telemetry/batch · /equipment\n/model/info · /model/reload · /healthz · /readyz",
        C_SERVE,
        fontsize=8.4,
    )

    # ---------- Слой 6: потребители и мониторинг ----------
    draw_panel(ax, 2, 8.5, 96, 13, "6. Потребители, мониторинг и непрерывное обучение", C_CONSUMER)
    b_ui = draw_box(
        ax, 5, 10.0, 21, 7.6,
        "UI дашборд\nui/app.py\n\nдашборд парка +\nформа прогноза",
        C_CONSUMER,
        fontsize=8.8,
    )
    b_alert = draw_box(
        ax, 29, 10.0, 21, 7.6,
        "Алерты об отказах\n\nalerts.critical →\nслужба механиков",
        C_CONSUMER,
        fontsize=8.8,
    )
    b_retrain = draw_box(
        ax, 53, 10.0, 21, 7.6,
        "Переобучение\nml/experiments.py\n\nretrain → export\n(вручную)",
        C_CONSUMER,
        fontsize=8.8,
    )
    b_mon = draw_box(
        ax, 77, 10.0, 18, 7.6,
        "Мониторинг\n\nлоги · метрики\n(дрейф — вручную)",
        C_CONSUMER,
        fontsize=8.8,
    )

    # ---------- Стрелки потоков ----------
    def top(b: tuple[float, float, float, float]) -> tuple[float, float]:
        return (b[0] + b[2] / 2, b[1] + b[3])

    def bottom(b: tuple[float, float, float, float]) -> tuple[float, float]:
        return (b[0] + b[2] / 2, b[1])

    def left(b: tuple[float, float, float, float]) -> tuple[float, float]:
        return (b[0], b[1] + b[3] / 2)

    def right(b: tuple[float, float, float, float]) -> tuple[float, float]:
        return (b[0] + b[2], b[1] + b[3] / 2)

    # Источники → потоковая обработка / ETL
    draw_arrow(ax, bottom(b_csv), top(b_etl), rad=-0.12)
    draw_arrow(ax, bottom(b_sim), top(b_prod))
    draw_arrow(ax, bottom(b_sens), top(b_cons), rad=0.10)
    draw_arrow(ax, right(b_prod), left(b_kafka))
    draw_arrow(ax, right(b_kafka), left(b_cons))

    # Consumer → хранилища и инференс
    draw_arrow(ax, (b_cons[0] + 5, b_cons[1]), top(b_ops), rad=0.10)
    draw_arrow(ax, bottom(b_cons), (b_inf[0] + b_inf[2] * 0.8, b_inf[1] + b_inf[3]), rad=0.18)

    # ETL → слои данных
    draw_arrow(ax, top(b_etl), (b_layers[0] + 6, b_layers[1]))

    # Слои → FeatureTransformer
    draw_arrow(ax, (b_layers[0] + b_layers[2] - 4, b_layers[1]), top(b_feat), rad=-0.10)

    # Цепочка ML
    draw_arrow(ax, right(b_feat), left(b_train))
    draw_arrow(ax, right(b_train), left(b_eval))

    # Feature store: чтение в инференсе и запись из API
    draw_arrow(ax, bottom(b_redis), (b_inf[0] + b_inf[2] - 3, b_inf[1] + b_inf[3]), rad=0.12)
    draw_arrow(ax, right(b_redis), (b_api[0] + b_api[2] - 8, b_api[1] + b_api[3]), rad=-0.18)

    # Реестр → инференс
    draw_arrow(ax, right(b_reg), left(b_inf))
    draw_arrow(ax, top(b_eval), (b_reg[0] + b_reg[2] / 2, b_reg[1] + b_reg[3]), rad=0.12)

    # Инференс ↔ API
    draw_arrow(ax, right(b_inf), left(b_api))
    draw_arrow(ax, bottom(b_api), top(b_ui), rad=0.10)
    draw_arrow(ax, bottom(b_api), top(b_alert), rad=-0.08)

    # Запись прогнозов в БД
    draw_arrow(ax, (b_api[0] + 4, b_api[1]), (b_ops[0] + b_ops[2] - 4, b_ops[1]), rad=-0.28)

    # Переобучение → обучение и hot reload
    draw_arrow(ax, top(b_retrain), bottom(b_train), rad=0.16)
    draw_arrow(ax, right(b_retrain), left(b_mon), rad=0.0)
    draw_arrow(ax, top(b_mon), (b_api[0] + b_api[2] - 5, b_api[1]), rad=-0.20)

    # ---------- Легенда ----------
    legend_items: list[tuple[str, str]] = [
        ("Источники данных", C_SRC),
        ("Потоковая обработка", C_STREAM),
        ("Хранилища данных", C_STORE),
        ("ML-компоненты", C_ML),
        ("Сервинг модели", C_SERVE),
        ("Потребители / мониторинг", C_CONSUMER),
    ]
    for idx, (label, color) in enumerate(legend_items):
        x_pos: float = 4 + idx * 16.0
        ax.add_patch(
            FancyBboxPatch(
                (x_pos, 3.6),
                2.6,
                1.9,
                boxstyle="round,pad=0.12,rounding_size=0.4",
                linewidth=1.2,
                edgecolor=color,
                facecolor=color,
                alpha=0.35,
                zorder=3,
            )
        )
        ax.text(
            x_pos + 3.4,
            4.55,
            label,
            fontsize=8.6,
            va="center",
            color="#263238",
            zorder=4,
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Диаграмма сохранена: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_diagram()
