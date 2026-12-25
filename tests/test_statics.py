import numpy as np
import pytest

from magsep import StaticMap, load_config, recalibrate
from magsep.statics import ORES

CONFIG = load_config()
FIELD = CONFIG["magnetic_field"].value
DENSITY = CONFIG["pulp_density"].value
FLOW = CONFIG["feed_flow"].value


@pytest.mark.parametrize("ore", ORES)
def test_grade_is_a_falling_s_curve_over_induction(ore: str) -> None:
    statics = StaticMap.from_config(CONFIG, ore)
    field = np.linspace(-0.5, 1.0, 3001)
    grade = statics.grade(field, statics.optimal_density, FLOW)
    slope = np.gradient(grade, field)
    assert np.all(slope < 0)
    assert grade[[0, -1]] == pytest.approx([statics.grade_max, statics.grade_min], abs=0.01)
    # A single inflection, at the midpoint and halfway between the asymptotes
    assert field[np.argmin(slope)] == pytest.approx(statics.field_midpoint, abs=1e-3)
    middle = statics.grade(statics.field_midpoint, statics.optimal_density, FLOW)
    assert middle == pytest.approx((statics.grade_max + statics.grade_min) / 2)


@pytest.mark.parametrize("ore", ORES)
def test_grade_peaks_at_the_optimal_density(ore: str) -> None:
    statics = StaticMap.from_config(CONFIG, ore)
    density = np.arange(1240.0, 1531.0)
    grade = statics.grade(FIELD, density, FLOW)
    peak = int(np.argmax(grade))
    assert density[peak] == statics.optimal_density
    assert np.all(np.diff(grade[: peak + 1]) > 0)
    assert np.all(np.diff(grade[peak:]) < 0)


def test_flow_raises_grade_and_lowers_recovery() -> None:
    statics = StaticMap.from_config(CONFIG)
    flow = np.linspace(200, 600, 50)
    assert np.all(np.diff(statics.grade(FIELD, DENSITY, flow)) > 0)
    assert np.all(np.diff(statics.recovery(FIELD, DENSITY, flow)) < 0)


def test_ore_types_keep_their_ordering() -> None:
    m, mx, q = (StaticMap.from_config(CONFIG, ore) for ore in ORES)
    assert m.grade_max > mx.grade_max > q.grade_max
    assert m.field_slope > mx.field_slope > q.field_slope
    assert m.field_midpoint < mx.field_midpoint < q.field_midpoint
    assert m.optimal_density < mx.optimal_density < q.optimal_density
    for name in ("grade_max", "grade_field_slope", "grade_field_midpoint", "optimal_density"):
        nominal = CONFIG[name].value
        ends = [(CONFIG[f"ore_{o}_{name}"].low, CONFIG[f"ore_{o}_{name}"].high) for o in "mq"]
        assert all(nominal in pair for pair in ends), name


def test_unknown_ore_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown ore"):
        StaticMap.from_config(CONFIG, "X")


def test_batch_matches_single_points() -> None:
    statics = StaticMap.from_config(CONFIG)
    inputs = np.array([[0.1, 1300.0, 300.0], [0.17, 1500.0, 550.0]])
    batch = statics(inputs)
    assert batch.shape == (2, 2)
    for row, u in zip(batch, inputs, strict=True):
        assert row == pytest.approx([float(statics.grade(*u)), float(statics.recovery(*u))])


def test_packaged_coefficients_are_the_solved_ones() -> None:
    solved = recalibrate(CONFIG)
    for name, tolerance in (("grade_field_midpoint", 5e-4), ("recovery_flow_scale", 0.5)):
        assert CONFIG[name].value == pytest.approx(solved[name].value, abs=tolerance)


@pytest.mark.parametrize("change", [{"grade_field_slope": 4.0}, {"grade_max": 68.5}])
def test_recalibration_keeps_the_operating_point(change: dict[str, float]) -> None:
    statics = StaticMap.from_config(recalibrate(CONFIG.with_values(**change)))
    assert statics([FIELD, DENSITY, FLOW]) == pytest.approx([66.0, 80.0])


def test_impossible_recalibration_is_rejected() -> None:
    with pytest.raises(ValueError, match="midpoint"):
        recalibrate(CONFIG.with_values(optimal_density=1250.0))
    with pytest.raises(ValueError, match="flow scale"):
        recalibrate(CONFIG.with_values(recovery=96.0))


def test_values_outside_the_range_are_rejected() -> None:
    with pytest.raises(ValueError, match="outside"):
        CONFIG.with_values(grade_max=75.0)
