from __future__ import annotations

import pytest
import torch
from typing import Callable as Fn

from instances import catalogue, make
from telos import Model, always, eventually
from telos.deduction import Trace
from telos.syntax import Formula, Next, Until, Variable
from telos.algebras import (
    Algebra, Boltzmann, Boolean, Fuzzy, Goedel, Lukasiewicz, Mellowmax, Product, Robustness, Frank,
    Hamacher, Yager, SchweizerSklar, AczelAlsina, Dombi, SugenoWeber, LSE, KleeneDienes,
)
from telos.algebras.gradients import (
    DURATIONS, Reduction, Sampler, collapsing, finite, ladder, nonnegative, normalized, regime, selective,
)

TRIALS = 512
DURATION = DURATIONS[0]


def uniform(lo: float, hi: float) -> Sampler:
    def f(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, dtype=torch.float64) * (hi - lo) + lo
    return f


unit, unit_near = uniform(1e-3, 1 - 1e-3), uniform(1 - 2 ** -5, 1 - 1e-6)
real, real_near = uniform(-10., 10.), uniform(5., 10.)

Profile = tuple[Algebra, tuple[Sampler, Sampler], str, bool, bool, bool]

profiles: list[Profile] = [
    (make(Goedel), (unit, unit_near), 'dense', True, True, True),
    (make(KleeneDienes), (unit, unit_near), 'dense', True, True, True),
    (make(Lukasiewicz), (unit, unit_near), 'saturating', False, True, False),
    (make(Product), (unit, unit_near), 'exponential', False, True, False),
    (make(Robustness), (real, real_near), 'dense', True, True, True),
    (make(Frank), (unit, unit_near), 'exponential', False, True, False),
    (make(Hamacher), (unit, unit_near), 'exponential', False, True, False),
    (make(Yager), (unit, unit_near), 'saturating', False, True, False),
    (make(SchweizerSklar), (unit, unit_near), 'saturating', False, True, False),
    (make(AczelAlsina), (unit, unit_near), 'exponential', False, True, False),
    (make(Dombi), (unit, unit_near), 'polynomial', False, True, False),
    (make(SugenoWeber), (unit, unit_near), 'saturating', False, True, False),
    (make(LSE), (real, real_near), 'dense', False, True, True),
    (make(Boltzmann), (real, real_near), 'dense', False, False, True),
    (make(Mellowmax), (real, real_near), 'dense', False, True, True),
]
profiles = [(A.double(), samplers, *expected) for A, samplers, *expected in profiles]

params = pytest.mark.parametrize(
    'A, samplers, credit, is_selective, is_nonnegative, is_normalized',
    profiles,
    ids=[type(A).__name__ for A, *_ in profiles],
)


@pytest.fixture(autouse=True)
def seeded() -> None:
    torch.manual_seed(0)


def holds(A: Algebra, samplers: tuple[Sampler, ...], predicate) -> bool:
    return all(
        predicate(reduce)(sample((TRIALS, DURATION)))
        for reduce in (A.forall, A.exists)
        for sample in samplers
    )


@params
def test_credit_profile(
        A: Algebra,
        samplers: tuple[Sampler, Sampler],
        credit: str,
        is_selective: bool,
        is_nonnegative: bool,
        is_normalized: bool):
    wide, _ = samplers
    assert regime(DURATIONS, ladder(A.forall, wide, DURATIONS, TRIALS)) == credit


@params
def test_selectivity(
        A: Algebra,
        samplers: tuple[Sampler, Sampler],
        credit: str,
        is_selective: bool,
        is_nonnegative: bool,
        is_normalized: bool):
    assert holds(A, samplers, selective) == is_selective


p, q, r = atoms = tuple(map(Variable, 'pqr'))

formulas: list[Formula] = [
    always(~p | eventually(q)),
    Until(p, q) & always(r),
    eventually(always(p) & ~q),
    Until(~p | Next(q), always(r)),
    ~Until(p, q & eventually(~r)),
]


def evaluate(phi: Formula) -> Fn[[Algebra], Reduction]:
    return lambda A: lambda x: Model(A)(Trace(x, atoms) >> phi)


@params
@pytest.mark.parametrize('phi', formulas, ids=repr)
def test_formula_selectivity(
        A: Algebra,
        samplers: tuple[Sampler, Sampler],
        credit: str,
        is_selective: bool,
        is_nonnegative: bool,
        is_normalized: bool,
        phi: Formula):
    wide, _ = samplers

    assert selective(evaluate(phi)(A))(wide((TRIALS, len(atoms), DURATION))) == is_selective


@params
def test_nonnegativity(
        A: Algebra,
        samplers: tuple[Sampler, Sampler],
        credit: str,
        is_selective: bool,
        is_nonnegative: bool,
        is_normalized: bool):
    assert holds(A, samplers, nonnegative) == is_nonnegative


@params
def test_normalization(
        A: Algebra,
        samplers: tuple[Sampler, Sampler],
        credit: str,
        is_selective: bool,
        is_nonnegative: bool,
        is_normalized: bool):
    assert holds(A, samplers, normalized) == is_normalized


@params
def test_saturation_is_forward(
        A: Algebra,
        samplers: tuple[Sampler, Sampler],
        credit: str,
        is_selective: bool,
        is_nonnegative: bool,
        is_normalized: bool):
    wide, _ = samplers
    collapses = collapsing(A.forall, A.bot)(wide((TRIALS, DURATION)))
    assert collapses == (credit == 'saturating')


def mixed(A: Algebra, shape: tuple[int, ...]) -> torch.Tensor:
    x = (unit if isinstance(A, Fuzzy) else real)(shape)
    draw, share = torch.rand(shape), torch.linspace(0., .5, shape[0]).view(-1, *(1 for _ in shape[1:]))
    return torch.where(draw < share, A.top, torch.where(draw > 1 - share, A.bot, x))


operations: dict[str, Fn[[Algebra], Reduction]] = {
    'meet': lambda A: lambda x: A.meet(x[:, 0], x[:, 1]),
    'join': lambda A: lambda x: A.join(x[:, 0], x[:, 1]),
    'implies': lambda A: lambda x: A.implies(x[:, 0], x[:, 1]),
    'forall': lambda A: A.forall,
    'exists': lambda A: A.exists,
    'running_meet': lambda A: A.running_meet,
    'running_join': lambda A: A.running_join,
    'span_meet': lambda A: A.span_meet,
    **{repr(phi): evaluate(phi) for phi in formulas},
}


@pytest.mark.parametrize('operation', operations.values(), ids=operations.keys())
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize('cls', [cls for cls in catalogue if cls is not Boolean], ids=lambda cls: cls.__name__)
def test_finite(cls: type[Algebra], dtype: torch.dtype, operation: Fn[[Algebra], Reduction]):
    A = make(cls, trainable=True).to(dtype)
    x = mixed(A, (TRIALS, len(atoms), DURATION)).to(dtype)
    assert finite(operation(A), *A.parameters())(x)
