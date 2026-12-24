from __future__ import annotations

import torch
from abc import ABC
from functools import reduce
from itertools import accumulate
from torch import Tensor
from typing import Callable as Fn

from ..base import Algebra


def scan(fn: Fn[[Tensor, Tensor], Tensor]) -> Fn[[Tensor], Tensor]:
    def f(x: Tensor) -> Tensor:
        return torch.stack(list(accumulate(x.unbind(-1), func=fn)), dim=-1)
    return f


def fold(fn: Fn[[Tensor, Tensor], Tensor], initial: Tensor) -> Fn[[Tensor], Tensor]:
    def f(x: Tensor) -> Tensor:
        return reduce(fn, x.unbind(-1), initial)
    return f


def span(
        fn: Fn[[Tensor], Tensor],
        neutral: Tensor,
        bot: Tensor
) -> Fn[[Tensor], Tensor]:
    def f(x: Tensor) -> Tensor:
        n = x.size(-1)
        mask = torch.triu(torch.ones(n, n, device=x.device)).bool()
        return torch.where(mask, fn(torch.where(mask, x[..., None, :], neutral)), bot)
    return f


class Folded(Algebra, ABC):
    @property
    def dtype(self) -> torch.dtype: return self.top.dtype
    def running_meet(self, x: Tensor) -> Tensor: return scan(self.meet)(x)
    def running_join(self, x: Tensor) -> Tensor: return scan(self.join)(x)
    def exists(self, x: Tensor) -> Tensor: return fold(self.join, self.bot)(x)
    def forall(self, x: Tensor) -> Tensor: return fold(self.meet, self.top)(x)
    def span_meet(self, x: Tensor) -> Tensor: return span(self.running_meet, self.top, self.bot)(x)
    def span_join(self, x: Tensor) -> Tensor: return span(self.running_join, self.bot, self.bot)(x)
