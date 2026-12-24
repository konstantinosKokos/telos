from telos.algebras import (
    Algebra, Boltzmann, Boolean, Goedel, Lukasiewicz, Mellowmax, Product, Robustness, Frank,
    Hamacher, Yager, SchweizerSklar, AczelAlsina, Dombi, SugenoWeber, LSE, KleeneDienes,
)

catalogue: dict[type[Algebra], dict[str, float]] = {
    Boolean: {},
    Goedel: {},
    KleeneDienes: {},
    Robustness: {},
    Lukasiewicz: {},
    Product: {},
    Frank: dict(p=0.5),
    Hamacher: dict(p=2.),
    Yager: dict(p=2.),
    SchweizerSklar: dict(p=2.),
    AczelAlsina: dict(p=2.),
    Dombi: dict(p=2.),
    SugenoWeber: dict(p=1.),
    LSE: dict(p=2.),
    Boltzmann: dict(beta=2.),
    Mellowmax: dict(beta=2.),
}


def make(cls: type[Algebra], trainable: bool = False) -> Algebra:
    parameters = catalogue[cls]
    return cls(**parameters, trainable=trainable) if parameters else cls()
