"""Загрузка датасета AI4I 2020 Predictive Maintenance с проверкой целостности.

Основной источник — официальный репозиторий UCI (``ucimlrepo``), резервный —
открытое зеркало на Hugging Face: в закрытых сетях UCI часто недоступен.

Запуск:
    python -m ml.download_data
    python -m ml.download_data --dest ml/data/ai4i2020.csv --force
"""
from __future__ import annotations

import argparse
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_DEST: Path = Path("ml/data/ai4i2020.csv")
UCI_DATASET_ID: int = 601
HF_MIRROR_URL: str = (
    "https://huggingface.co/datasets/TinchoARS/AI4I-2020-Predictive-Maintenance"
    "/resolve/main/ai4i2020.csv"
)
EXPECTED_ROWS: int = 10_000
EXPECTED_COLUMNS: tuple[str, ...] = (
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)
EXPECTED_FAILURE_RATE: float = 0.0339


def fetch_from_uci(dest: Path) -> pd.DataFrame:
    """Скачивает датасет через официальный API UCI."""
    from ucimlrepo import fetch_ucirepo

    logger.info("Источник: UCI ML Repository (dataset id=%s)", UCI_DATASET_ID)
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    frame = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest, index=False)
    return frame


def fetch_from_mirror(dest: Path, timeout: int = 120) -> pd.DataFrame:
    """Скачивает датасет с публичного зеркала Hugging Face."""
    logger.info("Источник: зеркало Hugging Face (%s)", HF_MIRROR_URL)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(HF_MIRROR_URL, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Не удалось скачать датасет с зеркала: {exc}") from exc
    dest.write_bytes(payload)
    return pd.read_csv(dest, encoding="utf-8-sig")


def validate_dataset(frame: pd.DataFrame) -> None:
    """Проверяет, что получен именно AI4I 2020 и данные не повреждены."""
    columns = [str(column).strip() for column in frame.columns]
    missing = [column for column in EXPECTED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"В датасете нет обязательных колонок: {missing}")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Ожидалось {EXPECTED_ROWS} строк, получено {len(frame)}")
    failure_rate = float(frame["Machine failure"].mean())
    if abs(failure_rate - EXPECTED_FAILURE_RATE) > 0.002:
        raise ValueError(
            f"Доля отказов {failure_rate:.4f} не совпадает с ожидаемой {EXPECTED_FAILURE_RATE}"
        )
    logger.info(
        "Датасет проверен: %s строк, %.2f%% отказов", len(frame), failure_rate * 100
    )


def download(dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    """Возвращает путь к датасету, скачивая его при необходимости."""
    if dest.exists() and not force:
        logger.info("Датасет уже на месте: %s", dest)
        return dest

    frame: pd.DataFrame | None = None
    errors: list[str] = []
    for source in (fetch_from_uci, fetch_from_mirror):
        try:
            frame = source(dest)
            validate_dataset(frame)
            return dest
        except (
            ImportError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            errors.append(f"{source.__name__}: {exc}")
            logger.warning("Источник %s не подошёл: %s", source.__name__, exc)

    raise RuntimeError("Не удалось получить датасет. Ошибки:\n" + "\n".join(errors))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="куда сохранить CSV")
    parser.add_argument("--force", action="store_true", help="перекачать, даже если файл есть")
    args = parser.parse_args(argv)

    try:
        path = download(args.dest, force=args.force)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("Готово: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
