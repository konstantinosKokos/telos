import torch
from torch import Tensor
from torch.nn import Parameter

from ..components import Archimedean, Fuzzy, carrier, grad_within, image


class Hamacher(Archimedean, Fuzzy):
    def __init__(self, p: float, trainable: bool, eps: float = 1e-3):
        super().__init__()
        self._p = Parameter(torch.tensor(float(p)), requires_grad=trainable)
        self.eps = eps

    @property
    def p(self) -> Tensor:
        return torch.clamp(self._p, min=self.eps)

    @grad_within(carrier)
    def g(self, x: Tensor) -> Tensor:
        p = self.p
        return torch.log(p + (1 - p) * x) - torch.log(x)

    @grad_within(image)
    def g_inv(self, s: Tensor) -> Tensor:
        p, t = self.p, torch.exp(-s)
        return p * t / (1 + (p - 1) * t)
