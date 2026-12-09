"""Сервис инференса модели AI4I 2020 Predictive Maintenance.

Отвечает за загрузку версионированных артефактов (`model_v1.pt`,
`transformer_v1.joblib`, `metadata_v1.json`), валидацию их целостности
и расчёт вероятности отказа оборудования в реальном времени (< 50 мс).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ml.config import DEFAULT_WARNING_RATIO
from ml.train import DefaultBinaryClassifier

try:
    from ml.model import BinaryClassifier
except ImportError:
    BinaryClassifier = None  # type: ignore[assignment, misc]

logger = logging.getLogger("ml.inference")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "ml/models"


def risk_level_for_probability(
    probability: float,
    threshold: float,
    warning_ratio: float = DEFAULT_WARNING_RATIO,
) -> Literal["NORMAL", "WARNING", "CRITICAL"]:
    """Classifies risk using warning and critical cutoffs relative to model threshold."""
    if not 0.0 < warning_ratio < 1.0:
        raise ValueError("warning_ratio должен быть между 0 и 1.")
    if probability >= threshold:
        return "CRITICAL"
    if probability >= threshold * warning_ratio:
        return "WARNING"
    return "NORMAL"


class InferenceService:
    """Обёртка для загрузки артефактов и потокового/одиночного прогнозирования."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODELS_DIR / "model_v1.pt",
        transformer_path: Path = DEFAULT_MODELS_DIR / "transformer_v1.joblib",
        metadata_path: Path = DEFAULT_MODELS_DIR / "metadata_v1.json",
        device: str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.transformer_path = Path(transformer_path)
        self.metadata_path = Path(metadata_path)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.metadata: dict[str, Any] = {}
        self.transformer: Any = None
        self.model: nn.Module | None = None
        self.threshold: float = 0.70
        self.warning_ratio: float = DEFAULT_WARNING_RATIO
        self.model_version: str = "v1"

        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Загружает и проверяет целостность артефактов модели."""
        for artifact in (self.model_path, self.transformer_path, self.metadata_path):
            if not artifact.exists():
                raise FileNotFoundError(
                    f"Не найден артефакт модели: {artifact}. Сначала выполните `python -m ml.train`."
                )

        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.threshold = float(self.metadata.get("threshold", 0.70))
        self.warning_ratio = float(
            self.metadata.get("warning_ratio", DEFAULT_WARNING_RATIO)
        )
        if not 0.0 < self.warning_ratio < 1.0:
            raise ValueError(
                f"Некорректный warning_ratio в metadata: {self.warning_ratio}; "
                "ожидается значение между 0 и 1."
            )
        self.model_version = str(self.metadata.get("model_version", "v1"))
        input_dim = int(self.metadata.get("input_dim", 6))

        self.transformer = joblib.load(self.transformer_path)

        model_cls = BinaryClassifier if BinaryClassifier is not None else DefaultBinaryClassifier
        model = model_cls(input_dim=input_dim).to(self.device)
        state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model

        # Контрольная проверка (smoke-check) на одном синтетическом наблюдении
        self._verify_loaded_model()
        logger.info(
            "Модель %s успешно загружена (порог=%.2f, device=%s)",
            self.model_version,
            self.threshold,
            self.device,
        )

    def _verify_loaded_model(self) -> None:
        """Проверяет, что загруженный пайплайн корректно выдаёт вероятность в [0, 1]."""
        probe = self.predict_single(
            machine_type="M",
            air_temperature_k=300.0,
            process_temperature_k=310.0,
            rotational_speed_rpm=1500,
            torque_nm=40.0,
            tool_wear_min=50,
        )
        prob = probe["failure_probability"]
        if not (0.0 <= prob <= 1.0):
            raise RuntimeError(f"Некорректная вероятность при проверке модели: {prob}")

    @torch.no_grad()
    def predict_single(
        self,
        machine_type: str,
        air_temperature_k: float,
        process_temperature_k: float,
        rotational_speed_rpm: int,
        torque_nm: float,
        tool_wear_min: int,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Выполняет прогноз отказа для одного замера датчиков."""
        if self.model is None or self.transformer is None:
            raise RuntimeError("Артефакты модели не инициализированы.")

        active_threshold = float(threshold if threshold is not None else self.threshold)

        row_df = pd.DataFrame(
            [
                {
                    "type": str(machine_type).strip().upper(),
                    "air_temperature_k": float(air_temperature_k),
                    "process_temperature_k": float(process_temperature_k),
                    "rotational_speed_rpm": int(rotational_speed_rpm),
                    "torque_nm": float(torque_nm),
                    "tool_wear_min": int(tool_wear_min),
                }
            ]
        )

        features = np.asarray(self.transformer.transform(row_df), dtype=np.float32)
        tensor_x = torch.tensor(features, dtype=torch.float32, device=self.device)
        logits = self.model(tensor_x)
        if logits.ndim > 1:
            logits = logits.squeeze(-1)

        probability = float(torch.sigmoid(logits).cpu().item())
        is_failure = probability >= active_threshold

        risk_level = risk_level_for_probability(
            probability,
            active_threshold,
            self.warning_ratio,
        )

        return {
            "failure_probability": round(probability, 6),
            "predicted_failure": int(is_failure),
            "risk_level": risk_level,
            "threshold": active_threshold,
            "model_version": self.model_version,
        }