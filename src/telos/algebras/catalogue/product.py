import torch
from torch import Tensor

from ..components import Archimedean, Fuzzy, carrier, grad_within, image


class Product(Archimedean, Fuzzy):
    @grad_within(carrier)
    def g(self, x: Tensor) -> Tensor:
        return -torch.log(x)

    @grad_within(image)
    def g_inv(self, s: Tensor) -> Tensor:
        return torch.exp(-s)

    def meet(self, x: Tensor, y: Tensor) -> Tensor:
        return x * y

    def running_meet(self, x: Tensor) -> Tensor:
        return torch.cumprod(x, dim=-1)

    def forall(self, x: Tensor) -> Tensor:
        return torch.prod(x, dim=-1)
