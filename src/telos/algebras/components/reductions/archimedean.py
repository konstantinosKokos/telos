from __future__ import annotations

import torch
from abc import ABC, abstractmethod
from functools import wraps
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from typing import Callable as Fn

from .folded import Folded


class Archimedean(Folded, ABC):
    @abstractmethod
    def g(self, x: Tensor) -> Tensor: ...
    @abstractmethod
    def g_inv(self, s: Tensor) -> Tensor: ...

    def meet(self, x: Tensor, y: Tensor) -> Tensor: return self.g_inv(self.g(x) + self.g(y))
    def join(self, x: Tensor, y: Tensor) -> Tensor: return self.neg(self.meet(self.neg(x), self.neg(y)))
    def implies(self, x: Tensor, y: Tensor) -> Tensor:
        cond = x <= y
        x, y = torch.where(cond, self.top, x), torch.where(cond, self.top, y)
        return torch.where(cond, self.top, self.g_inv(self.g(y) - self.g(x)))
    def running_meet(self, x: Tensor) -> Tensor: return self.g_inv(torch.cumsum(self.g(x), dim=-1))
    def running_join(self, x: Tensor) -> Tensor: return self.neg(self.running_meet(self.neg(x)))
    def forall(self, x: Tensor) -> Tensor: return self.g_inv(self.g(x).sum(dim=-1))
    def exists(self, x: Tensor) -> Tensor: return self.neg(self.forall(self.neg(x)))


def saturating[A: Archimedean](g_inv: Fn[[A, Tensor], Tensor]) -> Fn[[A, Tensor], Tensor]:
    @wraps(g_inv)
    def f(self: A, s: Tensor) -> Tensor:
        inside = s < self.g(self.bot)
        return torch.where(inside, g_inv(self, torch.where(inside, s, 0.)), self.bot)
    return f


def carrier(_: Archimedean, x: Tensor) -> Tensor: return x
def image(A: Archimedean, x: Tensor) -> Tensor: return A.g(x)


def grad_within[A: Archimedean](
        domain: Fn[[A, Tensor], Tensor]
) -> Fn[[Fn[[A, Tensor], Tensor]], Fn[[A, Tensor], Tensor]]:
    def decorate(f: Fn[[A, Tensor], Tensor]) -> Fn[[A, Tensor], Tensor]:
        class Within(Function):
            @staticmethod
            def forward(ctx, algebra: A, x: Tensor, *params: Tensor) -> Tensor:
                ctx.algebra, ctx.params = algebra, params
                ctx.save_for_backward(x)
                return f(algebra, x)

            @staticmethod
            @once_differentiable
            def backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]:
                (x,), algebra = ctx.saved_tensors, ctx.algebra
                eps = torch.finfo(x.dtype).eps
                ends = torch.stack((algebra.bot, algebra.top)).to(x)
                bot, top = domain(algebra, ends)
                steps = ends.new_tensor((eps, -eps)) * ends.abs().clamp(min=1.)
                above, below = domain(algebra, ends + steps)
                x = torch.where(x.eq(bot), above, torch.where(x.eq(top), below, x)).requires_grad_()
                with torch.enable_grad():
                    return None, *torch.autograd.grad(f(algebra, x), (x, *ctx.params), grad)

        @wraps(f)
        def within(algebra: A, x: Tensor) -> Tensor:
            return Within.apply(algebra, x, *(p for p in algebra.parameters() if p.requires_grad))
        return within
    return decorate
