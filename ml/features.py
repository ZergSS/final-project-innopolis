"""Препроцессинг признаков AI4I: кодирование типа станка и стандартизация.

Трансформер сериализуется через joblib и переиспользуется сервисом инференса,
поэтому обучение и предсказание всегда идут через один и тот же объект.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ml.config import FEATURE_COLUMNS, RAW_TO_SNAKE, TYPE_ORDINAL_MAP


class FeatureTransformer:
    """Готовит матрицу признаков из сырого кадра данных AI4I.

    Признаки: тип станка в порядковой шкале и пять показаний датчиков.
    ``StandardScaler`` обучается только на train-выборке — вызов ``fit`` на
    тесте или валидации означал бы утечку информации.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.feature_names_: list[str] = list(FEATURE_COLUMNS)

    def _to_frame(self, data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("FeatureTransformer ожидает pandas.DataFrame")
        frame = data.rename(columns=RAW_TO_SNAKE).copy()
        duplicated = frame.columns[frame.columns.duplicated()].tolist()
        if duplicated:
            raise ValueError(
                f"Колонки дублируются после нормализации имён: {duplicated}. "
                "Передайте данные либо в сыром формате AI4I, либо уже в snake_case."
            )
        if "type_ordinal" not in frame.columns:
            if "type" not in frame.columns:
                raise ValueError("В данных нет колонки 'type' или 'type_ordinal'")
            frame["type_ordinal"] = (
                frame["type"].astype(str).str.strip().str.upper().map(TYPE_ORDINAL_MAP)
            )
        if frame["type_ordinal"].isna().any():
            unknown = sorted(frame.loc[frame["type_ordinal"].isna(), "type"].unique())
            raise ValueError(f"Неизвестные типы станка: {unknown}")
        missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"В данных нет обязательных признаков: {missing}")
        return frame

    def fit(self, data: pd.DataFrame) -> FeatureTransformer:
        self.scaler.fit(self._to_frame(data)[self.feature_names_].to_numpy(dtype=np.float64))
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        matrix = self._to_frame(data)[self.feature_names_].to_numpy(dtype=np.float64)
        return self.scaler.transform(matrix).astype(np.float32)

    def fit_transform(self, data: pd.DataFrame) -> np.ndarray:
        return self.fit(data).transform(data)
