"""Архитектура MLP-классификатора отказов оборудования."""
from __future__ import annotations

import torch
import torch.nn as nn


class BinaryClassifier(nn.Module):
    """Полносвязная сеть, возвращающая сырой логит отказа.

    Обучение идёт с ``BCEWithLogitsLoss``, поэтому сигмоида применяется только
    на инференсе. ``BatchNorm`` стабилизирует обучение при 3.39% положительного
    класса, ``Dropout`` снижает переобучение на 10 000 наблюдений.
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_features, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
