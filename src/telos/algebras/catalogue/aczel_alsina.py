import torch
from torch import Tensor
from torch.nn import Parameter

from ..components import Archimedean, Fuzzy, carrier, grad_within, image


class AczelAlsina(Archimedean, Fuzzy):
    def __init__(self, p: float, trainable: bool, eps: float = 1e-3):
        super().__init__()
        self._p = Parameter(torch.tensor(float(p)), requires_grad=trainable)
        self.eps = eps

    @property
    def p(self) -> Tensor:
        return torch.clamp(self._p, min=self.eps)

    @grad_within(carrier)
    def g(self, x: Tensor) -> Tensor:
        return (-torch.log(x)) ** self.p

    @grad_within(image)
    def g_inv(self, s: Tensor) -> Tensor:
        return torch.exp(-s ** (1 / self.p))
