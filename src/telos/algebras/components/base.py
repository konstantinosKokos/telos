from __future__ import annotations

from abc import ABC, abstractmethod
from torch import Tensor
from torch.nn import Module
from torch.nn.functional import pad


class Algebra(ABC, Module):
    top: Tensor
    bot: Tensor

    @abstractmethod
    def meet(self, x: Tensor, y: Tensor) -> Tensor: ...
    @abstractmethod
    def join(self, x: Tensor, y: Tensor) -> Tensor: ...
    @abstractmethod
    def implies(self, x: Tensor, y: Tensor) -> Tensor: ...
    @abstractmethod
    def neg(self, x: Tensor) -> Tensor: ...

    def rshift(self, x: Tensor) -> Tensor: return pad(x[..., 1:], pad=(0, 1), value=self.bot)

    @abstractmethod
    def running_meet(self, x: Tensor) -> Tensor: ...
    @abstractmethod
    def running_join(self, x: Tensor) -> Tensor: ...
    @abstractmethod
    def exists(self, x: Tensor) -> Tensor: ...
    @abstractmethod
    def forall(self, x: Tensor) -> Tensor: ...
    @abstractmethod
    def span_meet(self, x: Tensor) -> Tensor: ...
