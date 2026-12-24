import torch
from torch import Tensor
from torch.nn import Parameter

from ..components import Folded, Real


class LSE(Folded, Real):
    def __init__(self, p: float, trainable: bool, eps: float = 1e-3, **real: float):
        super().__init__(**real)
        self._p = Parameter(torch.tensor(float(p)), requires_grad=trainable)
        self.eps = eps

    @property
    def p(self) -> Tensor:
        return torch.clamp(self._p, min=self.eps)

    def meet(self, x: Tensor, y: Tensor) -> Tensor:
        p = self.p
        return -torch.logaddexp(-p * x, -p * y) / p

    def join(self, x: Tensor, y: Tensor) -> Tensor:
        p = self.p
        return torch.logaddexp(p * x, p * y) / p

    def implies(self, x: Tensor, y: Tensor) -> Tensor:
        p = self.p
        return torch.logaddexp(-p * x, p * y) / p

    def running_meet(self, x: Tensor) -> Tensor:
        p = self.p
        return -torch.logcumsumexp(-p * x, dim=-1) / p

    def running_join(self, x: Tensor) -> Tensor:
        p = self.p
        return torch.logcumsumexp(p * x, dim=-1) / p

    def forall(self, x: Tensor) -> Tensor:
        p = self.p
        return -torch.logsumexp(-p * x, dim=-1) / p

    def exists(self, x: Tensor) -> Tensor:
        p = self.p
        return torch.logsumexp(p * x, dim=-1) / p
