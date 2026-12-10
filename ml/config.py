"""Пути и константы ML-пайплайна AI4I 2020."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Пути относительны корня репозитория: команды запускаются как `python -m ml.train`
# из корня, а в metadata не попадают абсолютные пути машины разработчика.
DATA_DIR: Path = Path("ml/data")
MODELS_DIR: Path = Path("ml/models")
DOCS_DIR: Path = Path("docs")

CLEAN_DATASET_PATH: Path = Path("data/processed/clean.csv")
DATASET_PATH: Path = CLEAN_DATASET_PATH
DATASET_MANIFEST_PATH: Path = Path("ml/data/dataset_manifest.json")

MODEL_VERSION: str = "v1"
HOLDOUT_SEED: int = 42
RANDOM_SEED: int = HOLDOUT_SEED
DEFAULT_WARNING_RATIO: float = 0.5

MODEL_PATH: Path = MODELS_DIR / f"model_{MODEL_VERSION}.pt"
TRANSFORMER_PATH: Path = MODELS_DIR / f"transformer_{MODEL_VERSION}.joblib"
METADATA_PATH: Path = MODELS_DIR / f"metadata_{MODEL_VERSION}.json"

# Модель, которую обслуживает сервис инференса: финалист бенчмарка (sklearn-пайплайн).
# Артефакты v1 (PyTorch MLP) остаются воспроизводимыми через `python -m ml.train`.
SERVING_MODEL_VERSION: str = "v2"
SERVING_MODEL_PATH: Path = MODELS_DIR / f"model_{SERVING_MODEL_VERSION}.joblib"
SERVING_TRANSFORMER_PATH: Path = MODELS_DIR / f"transformer_{SERVING_MODEL_VERSION}.joblib"
SERVING_METADATA_PATH: Path = MODELS_DIR / f"metadata_{SERVING_MODEL_VERSION}.json"

TYPE_ORDINAL_MAP: dict[str, int] = {"L": 0, "M": 1, "H": 2}

FEATURE_COLUMNS: list[str] = [
    "type_ordinal",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

RAW_TO_SNAKE: dict[str, str] = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}
