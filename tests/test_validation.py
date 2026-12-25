import math
from pathlib import Path

import pytest

from magsep import Status, load_config
from magsep import validation as v

CONFIG = load_config()
SOLID = v.solids_density(CONFIG["feed_grade"].value)
FLOW = CONFIG["feed_flow"].value
DENSITY = CONFIG["pulp_density"].value
FIELD = CONFIG["magnetic_field"].value
DRUMS = CONFIG["drums_in_parallel"].value


def test_no_parameter_is_left_unverified() -> None:
    assert CONFIG.with_status(Status.UNVERIFIED) == []


def test_solids_density_limits() -> None:
    assert v.solids_density(0.0) == pytest.approx(v.QUARTZ_DENSITY)
    assert v.solids_density(v.MAGNETITE_FE) == pytest.approx(v.MAGNETITE_DENSITY)


def test_density_and_fraction_are_inverse() -> None:
    assert v.solids_fraction(v.density_at_fraction(0.37, SOLID), SOLID) == pytest.approx(0.37)


def test_two_drums_carry_the_nominal_load_and_one_does_not() -> None:
    load = v.solids_rate(FLOW, DENSITY, SOLID)
    low, high = v.RATED_SOLIDS
    assert low <= load / DRUMS <= high
    assert load > high
    assert load / DRUMS / v.DRUM_LENGTH <= v.FINISHING_SOLIDS[1]
    assert v.FINISHING_FLOW[1] >= FLOW / DRUMS / v.DRUM_LENGTH


def test_density_range_matches_tank_limits() -> None:
    limits = [v.density_at_fraction(x, SOLID) for x in v.COUNTERCURRENT_SOLIDS_FRACTION]
    parameter = CONFIG["pulp_density"]
    assert [parameter.low, parameter.high] == pytest.approx(limits, abs=5)


def test_bath_cannot_explain_the_rejected_time_constant() -> None:
    assert v.residence_time(v.bath_volume_bound(), FLOW / DRUMS) < 100


def test_recovery_noise_matches_numerical_derivatives() -> None:
    """Compare the propagated error with numerical derivatives."""
    a, b, recovery, error = 57.0, 66.0, 0.8, 1.5 / 66
    t = v.tailings_grade(a, b, recovery)

    def balance(x: float, y: float, z: float) -> float:
        return y * (x - z) / (x * (y - z))

    assert balance(a, b, t) == pytest.approx(recovery)
    h = 1e-5
    parts = [
        (balance(a + h, b, t) - balance(a - h, b, t)) / (2 * h) * error * a,
        (balance(a, b + h, t) - balance(a, b - h, t)) / (2 * h) * error * b,
        (balance(a, b, t + h) - balance(a, b, t - h)) / (2 * h) * error * t,
    ]
    noise, correlation = v.recovery_noise(a, b, recovery, error)
    assert noise == pytest.approx(100 * math.hypot(*parts), rel=1e-5)
    assert correlation == pytest.approx(parts[1] / math.hypot(*parts), rel=1e-5)
    assert CONFIG["recovery_noise_std"].value == pytest.approx(noise, abs=0.05)
    assert CONFIG["noise_correlation"].value == pytest.approx(correlation, abs=0.005)


def test_operating_point_is_consistent() -> None:
    assert v.static_grade(CONFIG, FIELD, DENSITY, FLOW) == pytest.approx(66, abs=0.05)
    assert v.static_recovery(CONFIG, FIELD, DENSITY, FLOW) == pytest.approx(80, abs=0.1)


def test_grade_and_recovery_conflict_over_induction() -> None:
    assert v.static_grade(CONFIG, 0.18, DENSITY, FLOW) < v.static_grade(CONFIG, 0.12, DENSITY, FLOW)
    assert v.static_recovery(CONFIG, 0.18, DENSITY, FLOW) > v.static_recovery(
        CONFIG, 0.12, DENSITY, FLOW
    )


@pytest.mark.parametrize("density", [1240.0, 1400.0, 1530.0])
@pytest.mark.parametrize("flow", [200.0, 400.0, 600.0])
def test_outputs_stay_in_range(density: float, flow: float) -> None:
    grade, recovery = CONFIG["grade"], CONFIG["recovery"]
    assert grade.low is not None and grade.high is not None
    assert recovery.low is not None and recovery.high is not None
    assert grade.low <= v.static_grade(CONFIG, FIELD, density, flow) <= grade.high
    assert recovery.low <= v.static_recovery(CONFIG, FIELD, density, flow) <= recovery.high


def test_every_configured_value_is_documented() -> None:
    text = (Path(__file__).parents[1] / "PARAMETERS.md").read_text(encoding="utf-8")
    numbers = set(text.replace("|", " ").replace("\N{MINUS SIGN}", "-").split())
    for name, parameter in CONFIG.items():
        if name == "sampling_time":
            continue
        forms = {f"{parameter.value:g}", str(parameter.value), f"{parameter.value:.1e}"}
        forms |= {form.replace("e-0", "e-") for form in forms}
        forms |= {form.replace(".0e", "e") for form in forms}
        assert forms & numbers, name
