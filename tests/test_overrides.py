from __future__ import annotations

import math
import pytest
import torch
from torch import Tensor
from typing import Callable as Fn
from functools import reduce
from itertools import accumulate

from instances import catalogue, make
from telos.algebras import (
    Algebra, Archimedean, Lifted, Lukasiewicz, Product, Frank, Hamacher, Yager, SchweizerSklar,
    AczelAlsina, Dombi, SugenoWeber, State, Folded,
)
from telos.algebras.components import scan, fold, span
from telos.algebras.properties import close, generated


def every[A: Algebra](kind: type[A]) -> list[A]:
    return [make(cls) for cls in catalogue if issubclass(cls, kind)]


batch, time = 4, 12

checks: list[tuple[str, Fn[[Folded], Fn[[Tensor], Tensor]]]] = [
    ('running_meet', lambda A: scan(A.meet)),
    ('running_join', lambda A: scan(A.join)),
    ('forall',       lambda A: fold(A.meet, A.top)),
    ('exists',       lambda A: fold(A.join, A.bot)),
    ('span_meet',    lambda A: span(scan(A.meet), A.top, A.bot)),
    ('span_join',    lambda A: span(scan(A.join), A.bot, A.bot)),
]


@pytest.fixture(scope='module')
def samples() -> dict[torch.dtype, Tensor]:
    torch.manual_seed(0)
    return {
        torch.float32: torch.rand(batch, time),
        torch.bool: torch.rand(batch, time) > 0.5,
    }


def grad(out: Tensor, x: Tensor) -> Tensor:
    return torch.autograd.grad(out.sum(), x)[0]


@pytest.mark.parametrize('A', every(Folded), ids=lambda a: type(a).__name__)
@pytest.mark.parametrize('name, reference', checks, ids=[c[0] for c in checks])
def test_override(
        A: Folded,
        samples: dict[torch.dtype, Tensor],
        name: str,
        reference: Fn[[Folded], Fn[[Tensor], Tensor]]):
    x = samples[A.dtype].clone().requires_grad_(A.dtype.is_floating_point)
    override, spec = getattr(A, name)(x), reference(A)(x)
    assert close(override, spec)
    if x.requires_grad:
        assert close(grad(override, x), grad(spec, x))


@pytest.mark.parametrize('A', every(Archimedean), ids=lambda a: type(a).__name__)
def test_unit(A: Archimedean):
    zero = torch.zeros_like(A.top)
    assert close(A.g(A.top), zero)
    assert close(A.g_inv(zero), A.top)


closed_forms: dict[type[Archimedean], Fn[[Tensor, Tensor], Tensor]] = {
    Lukasiewicz: lambda x, y: torch.clamp(x + y - 1, min=0.),
    Product: lambda x, y: x * y,
    Frank: lambda x, y: torch.log1p((0.5 ** x - 1) * (0.5 ** y - 1) / (0.5 - 1)) / math.log(0.5),
    Hamacher: lambda x, y: x * y / (2 - (x + y - x * y)),
    Yager: lambda x, y: torch.clamp(1 - torch.sqrt((1 - x) ** 2 + (1 - y) ** 2), min=0.),
    SchweizerSklar: lambda x, y: torch.sqrt(torch.clamp(x ** 2 + y ** 2 - 1, min=0.)),
    AczelAlsina: lambda x, y: torch.exp(-torch.sqrt(torch.log(x) ** 2 + torch.log(y) ** 2)),
    Dombi: lambda x, y: 1 / (1 + torch.sqrt((1 / x - 1) ** 2 + (1 / y - 1) ** 2)),
    SugenoWeber: lambda x, y: torch.clamp((x + y - 1 + x * y) / 2, min=0.),
}


@pytest.mark.parametrize('A', every(Archimedean), ids=lambda a: type(a).__name__)
def test_generated(A: Archimedean, samples: dict[torch.dtype, Tensor]):
    x = samples[torch.float32]
    assert generated(closed_forms[type(A)], A.g, A.g_inv)(x, x.flip(0))


lifted: list[Lifted] = every(Lifted)


def ticks[S: State](A: Lifted[S], x: Tensor) -> list[S]:
    return [A.embed(x[..., i]) for i in range(x.size(-1))]


@pytest.mark.parametrize('A', lifted, ids=lambda a: type(a).__name__)
def test_lifted_override(A: Lifted):
    torch.manual_seed(0)
    x = (torch.rand(batch, time) * 20 - 10).requires_grad_(True)
    override = A.running_meet(x)
    spec = torch.stack([A.readout(s) for s in accumulate(ticks(A, x), lambda a, b: a.combine(b))], dim=-1)
    assert close(override, spec)
    assert close(grad(override, x), grad(spec, x))


@pytest.mark.parametrize('A', lifted, ids=lambda a: type(a).__name__)
def test_lifted_span(A: Lifted):
    torch.manual_seed(0)
    x = torch.rand(batch, time) * 20 - 10
    windows = A.span_meet(x)
    parts = ticks(A, x)
    for t in range(time):
        for u in range(time):
            reference = (A.readout(reduce(lambda a, b: a.combine(b), parts[t:u + 1])) if u >= t
                         else A.bot.expand(batch))
            assert close(windows[..., t, u], reference)
