import math

import numpy as np
import pytest

from magsep.tuning import Parameter, Tuning, Values, tune

SPACE = (
    Parameter("gain", -2.0, 4.0, 3.0),
    Parameter("weight", 1e-4, 1e2, 10.0, log=True),
    Parameter("horizon", 2, 30, 25, integer=True),
)
DEFAULTS = {p.name: p.default for p in SPACE}


def smooth(values: Values) -> float:
    return (
        (values["gain"] - 0.5) ** 2
        + math.log10(values["weight"] / 0.1) ** 2
        + ((values["horizon"] - 10) / 10) ** 2
    )


@pytest.mark.parametrize("budget", [1, 2, 3, 10, 31])
def test_budget_is_spent_exactly_and_starts_at_the_defaults(budget: int) -> None:
    calls: list[dict[str, float]] = []

    def evaluate(values: Values) -> float:
        calls.append(dict(values))
        return smooth(values)

    result = tune(SPACE, evaluate, budget, 0)
    assert len(calls) == budget
    assert result.values == tuple(calls)
    assert result.scores == tuple(smooth(v) for v in calls)
    assert calls[0] == pytest.approx(DEFAULTS)


def test_values_are_in_range_and_integers_are_integral() -> None:
    # A score that pulls to the corner makes the local steps hit the limits.
    result = tune(SPACE, lambda v: v["gain"] + v["weight"] + v["horizon"], 100, 1)
    for values in result.values:
        for p in SPACE:
            assert p.low <= values[p.name] <= p.high
        assert values["horizon"].is_integer()


def test_seed_determines_the_search() -> None:
    first = tune(SPACE, smooth, 30, 5)
    assert tune(SPACE, smooth, 30, 5) == first
    assert tune(SPACE, smooth, 30, 6).values != first.values
    assert tune(SPACE, smooth, 30, np.random.SeedSequence(5)) == first


def test_best_is_the_smallest_score() -> None:
    result = Tuning(({"a": 1.0}, {"a": 2.0}, {"a": 3.0}), (5.0, -1.0, 4.0))
    assert result.best == {"a": 2.0}
    assert result.best_score == -1.0


@pytest.mark.parametrize("seed", range(5))
def test_search_approaches_the_minimum(seed: int) -> None:
    result = tune(SPACE, smooth, 100, seed)
    assert result.best_score < 0.1 < result.scores[0]
    assert result.best["gain"] == pytest.approx(0.5, abs=0.3)
    assert math.log10(result.best["weight"]) == pytest.approx(-1, abs=0.3)
    assert result.best["horizon"] == pytest.approx(10, abs=3)


def test_nan_score_is_rejected() -> None:
    with pytest.raises(ValueError, match="not a number"):
        tune(SPACE, lambda _: math.nan, 5, 0)


def test_empty_budget_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        tune(SPACE, smooth, 0, 0)


@pytest.mark.parametrize(
    ("low", "high", "default", "log", "message"),
    [
        (1.0, 1.0, 1.0, False, "range"),
        (2.0, 1.0, 1.5, False, "range"),
        (0.0, 1.0, 2.0, False, "default"),
        (0.0, 1.0, -1.0, False, "default"),
        (0.0, 1.0, 0.5, True, "positive"),
        (-1.0, 1.0, 0.5, True, "positive"),
    ],
)
def test_invalid_parameter_is_rejected(
    low: float, high: float, default: float, log: bool, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Parameter("p", low, high, default, log=log)


@pytest.mark.parametrize("parameter", SPACE[:2], ids=lambda p: p.name)
def test_value_and_unit_are_inverse(parameter: Parameter) -> None:
    for unit in np.linspace(0, 1, 11).tolist():
        assert parameter.unit(parameter.value(unit)) == pytest.approx(unit, abs=1e-12)
    assert parameter.value(0) == pytest.approx(parameter.low)
    assert parameter.value(1) == pytest.approx(parameter.high)


def test_integer_value_survives_the_round_trip() -> None:
    horizon = SPACE[2]
    for value in range(2, 31):
        assert horizon.value(horizon.unit(value)) == value
