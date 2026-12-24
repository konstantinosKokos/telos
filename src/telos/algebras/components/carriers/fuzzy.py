import torch
from abc import ABC
from torch import Tensor

from ..base import Algebra


class Fuzzy(Algebra, ABC):
    def __init__(self):
        super().__init__()
        self.register_buffer('top', torch.tensor(1.))
        self.register_buffer('bot', torch.tensor(0.))

    def neg(self, x: Tensor) -> Tensor:
        return 1 - x
