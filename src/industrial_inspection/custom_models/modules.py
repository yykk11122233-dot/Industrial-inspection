# coding:utf-8
from typing import Iterable, List

import torch
import torch.nn as nn


class _BiFPNAdd(nn.Module):
    """Fast normalized weighted feature fusion used by BiFPN."""

    def __init__(self, channels: int, n_inputs: int, eps: float = 1e-4):
        super().__init__()
        self.channels = channels
        self.n_inputs = n_inputs
        self.eps = eps
        self.weights = nn.Parameter(torch.ones(n_inputs, dtype=torch.float32))
        self.activation = nn.SiLU()

    def _normalize_weights(self) -> torch.Tensor:
        weights = torch.relu(self.weights)
        return weights / (weights.sum() + self.eps)

    def forward(self, inputs: Iterable[torch.Tensor]) -> torch.Tensor:
        features: List[torch.Tensor] = list(inputs)
        if len(features) != self.n_inputs:
            raise ValueError(f"Expected {self.n_inputs} input features, got {len(features)}")

        weights = self._normalize_weights()
        fused = sum(weight * feature for weight, feature in zip(weights, features))
        return self.activation(fused)


class BiFPNAdd2(_BiFPNAdd):
    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__(channels=channels, n_inputs=2, eps=eps)


class BiFPNAdd3(_BiFPNAdd):
    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__(channels=channels, n_inputs=3, eps=eps)
