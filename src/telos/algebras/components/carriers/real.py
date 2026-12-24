import torch
from abc import ABC
from torch import Tensor

from ..base import Algebra


class Real(Algebra, ABC):
    def __init__(self, bound: float = 1e3):
        super().__init__()
        self.register_buffer('top', torch.tensor(float(bound)))
        self.register_buffer('bot', torch.tensor(-float(bound)))

    def neg(self, x: Tensor) -> Tensor:
        return -x
