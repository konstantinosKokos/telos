from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Parameter
from typing import Callable as Fn

from ..components import Lifted, Real, State


class BoltzmannState(State):
    def __init__(self, max: Tensor, weight: Tensor, wsum: Tensor):
        self.max = max
        self.weight = weight
        self.wsum = wsum

    def combine(self, other: BoltzmannState) -> BoltzmannState:
        m = torch.maximum(self.max, other.max)
        wa = torch.exp(torch.nan_to_num(self.max - m, nan=0.))
        wb = torch.exp(torch.nan_to_num(other.max - m, nan=0.))
        return BoltzmannState(
            max=m,
            weight=wa * self.weight + wb * other.weight,
            wsum=wa * self.wsum + wb * other.wsum,
        )

    def neutral(self) -> BoltzmannState:
        return BoltzmannState(
            max=self.max.new_tensor(float('-inf')),
            weight=self.weight.new_tensor(0.),
            wsum=self.wsum.new_tensor(0.),
        )

    def zip_with(self, other: BoltzmannState, fn: Fn[[Tensor, Tensor], Tensor]) -> BoltzmannState:
        return BoltzmannState(fn(self.max, other.max), fn(self.weight, other.weight), fn(self.wsum, other.wsum))

    @property
    def duration(self) -> int: return self.max.size(-1)

    @property
    def device(self) -> torch.device: return self.max.device


class Boltzmann(Lifted[BoltzmannState], Real):
    def __init__(self, beta: float, trainable: bool = False, **real: float):
        super().__init__(**real)
        self._beta = Parameter(torch.tensor(float(beta)), requires_grad=trainable)

    @property
    def beta(self) -> Tensor:
        return torch.clamp(self._beta, min=1e-3)

    def embed(self, x: Tensor) -> BoltzmannState:
        return BoltzmannState(max=-self.beta * x, weight=torch.ones_like(x), wsum=x)

    def readout(self, s: BoltzmannState) -> Tensor:
        return s.wsum / torch.where(s.weight == 0, torch.ones_like(s.weight), s.weight)
