"""Tuning of the controllers with the same budget for every method.

One evaluation is one set of values tried on the tuning runs. Every method gets the same
number of them, the same search and the same runs. What the runs and the score are is decided
by the caller: the protocol of the comparison fixes them.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from magsep.statics import Array

Values = Mapping[str, float]

LOCAL_SPREAD = (0.2, 0.05)  # first and last, in units of the range of a parameter


@dataclass(frozen=True, slots=True)
class Parameter:
    """A tuned number: its range, scale and the value tried first."""

    name: str
    low: float
    high: float
    default: float
    log: bool = False
    integer: bool = False

    def __post_init__(self) -> None:
        if not self.low < self.high or not self.low <= self.default <= self.high:
            raise ValueError(f"{self.name}: the default must be inside a range that is not empty")
        if self.log and self.low <= 0:
            raise ValueError(f"{self.name}: a logarithmic range must be positive")

    def value(self, unit: float) -> float:
        """Map 0 ... 1 to the range."""
        if self.log:
            value = self.low * (self.high / self.low) ** unit
        else:
            value = self.low + (self.high - self.low) * unit
        if self.integer:
            value = round(value)
        return float(min(max(value, self.low), self.high))

    def unit(self, value: float) -> float:
        """Inverse of ``value``, without the rounding."""
        if self.log:
            return math.log(value / self.low) / math.log(self.high / self.low)
        return (value - self.low) / (self.high - self.low)


@dataclass(frozen=True, slots=True)
class Tuning:
    """All evaluations in their order."""

    values: tuple[dict[str, float], ...]
    scores: tuple[float, ...]

    @property
    def best(self) -> dict[str, float]:
        return self.values[int(np.argmin(self.scores))]

    @property
    def best_score(self) -> float:
        return min(self.scores)


def tune(
    space: Sequence[Parameter],
    evaluate: Callable[[Values], float],
    budget: int,
    seed: int | np.random.SeedSequence,
) -> Tuning:
    """Minimize ``evaluate`` with exactly ``budget`` calls.

    The first call gets the defaults. Half of the rest is a Latin hypercube over the whole
    space, the other half are normal steps around the best point so far, with a spread that
    shrinks.
    """
    if budget < 1:
        raise ValueError("the budget must be at least one evaluation")
    rng = np.random.default_rng(seed)
    values: list[dict[str, float]] = []
    scores: list[float] = []
    points: list[Array] = []

    def attempt(point: Array) -> None:
        chosen = {p.name: p.value(float(x)) for p, x in zip(space, point, strict=True)}
        score = float(evaluate(chosen))
        if math.isnan(score):
            raise ValueError(f"the score of {chosen} is not a number")
        points.append(point)
        values.append(chosen)
        scores.append(score)

    attempt(np.array([p.unit(p.default) for p in space]))
    spread_out = budget // 2
    if spread_out:
        for point in qmc.LatinHypercube(len(space), rng=rng).random(spread_out):
            attempt(point)
    local = budget - 1 - spread_out
    for spread in np.geomspace(*LOCAL_SPREAD, local) if local > 0 else ():
        centre = points[int(np.argmin(scores))]
        attempt(np.clip(centre + spread * rng.standard_normal(len(space)), 0, 1))
    return Tuning(tuple(values), tuple(scores))
