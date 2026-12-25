import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import binom

from magsep.config import Status, load_config
from magsep.methods import METHODS
from magsep.process import input_range
from magsep.protocol import (
    BASELINE_METHODS,
    EVALUATION_SEEDS,
    FAMILY_CONFIDENCE,
    MAIN_METHOD,
    OPPOSITE_DRIFT,
    S2_GRADES,
    SCENARIOS,
    SEARCH_SEED,
    TIMING_SEEDS,
    TUNING_RUNS,
    TUNING_SEEDS,
    VARIANTS,
    Setup,
    Stream,
    Verdict,
    applicable,
    common_recovery,
    filter_counts,
    input_travel,
    largest_error,
    median_interval,
    output_rmse,
    overloaded_share,
    paired_differences,
    share_below,
    step_response,
    stream,
    tracking_error,
    unavoidable_share,
    verdict,
)
from magsep.simulation import Trajectory
from magsep.statics import StaticMap, recalibrate

CONFIG = load_config()
RUNS = {**SCENARIOS, **OPPOSITE_DRIFT, **TUNING_RUNS}


def trajectory(grade: list[float], reference: list[float] | None = None) -> Trajectory:
    n = len(grade)
    output = np.column_stack([grade, np.full(n, 80.0)])
    wanted = np.column_stack([reference or [66.0] * n, np.full(n, 80.0)])
    applied = np.tile([0.154, 1400.0, 400.0], (n, 1))
    return Trajectory(wanted, applied, output, output, output)


def setup(name: str = "S1", seed: int = TUNING_SEEDS[0]) -> Setup:
    return RUNS[name].setup(name, CONFIG, seed)


def test_seed_sets_do_not_overlap_each_other_or_earlier_checks() -> None:
    sets = [range(30), range(100, 103), TUNING_SEEDS, [SEARCH_SEED], EVALUATION_SEEDS, TIMING_SEEDS]
    seeds = [seed for group in sets for seed in group]
    assert len(seeds) == len(set(seeds))
    assert len(EVALUATION_SEEDS) == 30


def test_streams_are_reproducible_and_different() -> None:
    first = [np.random.default_rng(stream(1, k, run)).random() for k in Stream for run in "ab"]
    again = [np.random.default_rng(stream(1, k, run)).random() for k in Stream for run in "ab"]
    assert first == again
    assert len(set(first)) == len(first)


def test_methods_exist() -> None:
    assert {MAIN_METHOD, *BASELINE_METHODS} <= set(METHODS)


@pytest.mark.parametrize("name", RUNS)
def test_setup_gives_the_same_process_every_time(name: str) -> None:
    one, two = setup(name), setup(name)
    readings = [s.process().step(s.initial_input).measured for s in (one, one, two)]
    np.testing.assert_array_equal(readings[0], readings[1])
    np.testing.assert_array_equal(readings[0], readings[2])
    assert one.reference.shape == (len(one.disturbances), 2)
    assert 0 <= RUNS[name].first < len(one.disturbances)


@pytest.mark.parametrize("name", [n for n in RUNS if n != "S2"])
def test_setpoints_are_steady_states_within_the_ranges(name: str) -> None:
    low, high = input_range(CONFIG)
    grid = np.stack(
        np.meshgrid([0.154], np.linspace(low[1], high[1], 291), np.linspace(low[2], high[2], 401)),
        axis=-1,
    ).reshape(-1, 3)
    outputs = StaticMap.from_config(CONFIG)(grid)
    for reference in np.unique(setup(name).reference, axis=0):
        distance = np.abs(outputs - reference) / [0.05, 0.2]
        assert distance.max(axis=1).min() < 1


def test_s2_recovery_is_the_highest_common_one() -> None:
    # On the crest the flow for 66.5 % Fe is 500 m^3/h, and lower grades need lower density.
    expected = StaticMap.from_config(CONFIG)([0.154, 1400.0, 500.0])[1]
    assert common_recovery(CONFIG, S2_GRADES) == pytest.approx(expected, abs=0.06)
    with pytest.raises(ValueError, match="no recovery"):
        common_recovery(CONFIG, [65.0, 68.0])


def test_scenario_disturbances() -> None:
    assert setup("S3").disturbances.flow[[59, 60]].tolist() == [0, 100]
    assert setup("S4-down").disturbances.drift[-1].tolist() == [-4, -6.5]
    assert setup("S4-up").disturbances.drift[-1].tolist() == [4, 6.5]
    assert setup("S5-outliers").disturbances.outlier.astype(bool).sum() == 50
    assert setup("S5-rare").disturbances.outlier.astype(bool).sum() == 12
    assert setup("S5-stuck").disturbances.stuck.sum() == 5 * 6
    assert setup("ORE").disturbances.ore[79:81] == ("M", "Q")


def test_training_data() -> None:
    nominal = SCENARIOS["S1"].training(CONFIG, 1)
    np.testing.assert_array_equal(
        nominal.measured, SCENARIOS["S5-stuck"].training(CONFIG, 1).measured
    )
    partial = SCENARIOS["S6"].training(CONFIG, 1)
    assert len(nominal) == len(partial) == 400
    assert partial.inputs[:, 1].max() <= 1385 and partial.inputs[:, 2].max() <= 400
    ore = SCENARIOS["ORE"].training(CONFIG, 1)
    np.testing.assert_allclose(ore.clean, StaticMap.from_config(CONFIG, "M")(ore.inputs))


def test_errors() -> None:
    run = trajectory([66.0, 69.0, 62.0])
    shifted = replace(run, reference=run.reference + np.array([0.0, 10.0]))
    assert output_rmse(shifted, first=1) == pytest.approx((math.sqrt(12.5), 10))
    assert tracking_error(shifted, first=1) == pytest.approx(math.sqrt(12.5 + 9))
    assert largest_error(shifted) == (4, 10)
    assert share_below(run, 65.0) == pytest.approx(1 / 3)


def test_unavoidable_share_of_a_downward_drift() -> None:
    # The highest grade is 67.0: 65 is out of reach once the drift passes -2 of -4.
    assert unavoidable_share(setup("S4-down")) == pytest.approx(0.5, abs=0.01)
    assert unavoidable_share(setup("S4-up")) == 0


def test_travel_and_load_count_the_first_move_and_the_disturbance() -> None:
    run = trajectory([66.0] * 180)
    run.applied[:, 1] = 1420.0
    assert input_travel(run, setup("S3")) == pytest.approx((1 / 180, 0))
    run.applied[:, 1:] = [1400.0, 550.0]  # rated 614 m^3/h, 650 with the disturbance
    assert overloaded_share(run, setup("S3")) == pytest.approx(120 / 180)


@pytest.mark.parametrize(
    ("grade", "old", "new", "expected"),
    [
        ([65, 65, 65.5, 65.96, 66.2, 66], 65.0, 66.0, (20, 2)),
        ([65, 65, 65, 65.1, 65.2, 65.3], 65.0, 66.0, (0, math.inf)),
        ([66, 66, 65.5, 64.9, 65, 65], 66.0, 65.0, (10, 2)),
    ],
    ids=["up", "not reached", "down"],
)
def test_step_response(
    grade: list[float], old: float, new: float, expected: tuple[float, float]
) -> None:
    run = trajectory(grade, [old] * 2 + [new] * 4)
    assert step_response(run, 2, 6) == pytest.approx(expected)


def test_filter_counts_shift_by_one_step() -> None:
    outlier = np.array([0.0, 4.5, 0.0, 4.5])
    accepted = [True, True, False, False]  # the last outlier is never judged
    assert filter_counts(accepted, outlier) == (1, 2, 1)


@pytest.mark.parametrize("confidence", [0.95, FAMILY_CONFIDENCE])
def test_median_interval_is_the_shortest_with_enough_confidence(confidence: float) -> None:
    low, high = median_interval(np.arange(1, 31)[::-1], confidence)
    assert low + high == 31
    assert 1 - 2 * binom.cdf(low - 1, 30, 0.5) >= confidence
    assert 1 - 2 * binom.cdf(low, 30, 0.5) < confidence
    with pytest.raises(ValueError, match="too few"):
        median_interval([1.0, 2.0], confidence)


def test_failed_runs_in_pairs() -> None:
    inf = math.inf
    assert paired_differences([1, inf, 1, inf], [3, 1, inf, inf]).tolist() == [-2, inf, -inf, 0]
    with pytest.raises(ValueError, match="NaN"):
        paired_differences([math.nan], [1])


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (-0.3, -0.2, Verdict.BETTER),
        (0.2, 0.3, Verdict.WORSE),
        (-0.1, 0.1, Verdict.SAME),
        (-0.3, -0.05, Verdict.OPEN),
        (-0.3, 0.3, Verdict.OPEN),
    ],
)
def test_verdict(low: float, high: float, expected: Verdict) -> None:
    assert verdict(low, high) is expected


def test_variants_can_be_built() -> None:
    for name, variant in VARIANTS.items():
        config = variant.config(CONFIG)
        for scenario in applicable(variant, CONFIG):
            RUNS[scenario].setup(scenario, config, TUNING_SEEDS[0]).process()
        if variant.retune:
            for tuning, run in TUNING_RUNS.items():
                run.setup(tuning, config, TUNING_SEEDS[0]).process()
        without = set(variant.scenarios) - set(applicable(variant, CONFIG))
        assert without == ({"S2"} if name == "grade_density_curvature=5e-05" else set())


# Assumptions without a variant, with the reasons given in PROTOCOL.md.
CANCELLED = {"grade_min", "grade_max", "grade_field_slope"}  # by the operating point
COVERED = {"outlier_fraction"}  # by S5-rare and S5-outliers


def test_every_assumption_has_a_variant_or_a_reason() -> None:
    varied = {name for variant in VARIANTS.values() for name in variant.values}
    varied |= {"grade_drift", "recovery_drift"}
    missing = set(CONFIG.with_status(Status.ASSUMPTION)) - varied - CANCELLED - COVERED
    assert {name for name in missing if not name.startswith("ore_m_")} == set()


@pytest.mark.parametrize("name", sorted(CANCELLED))
def test_cancelled_parameters_do_not_change_the_nominal_map(name: str) -> None:
    inputs = np.array([[0.154, 1300.0, 300.0], [0.154, 1500.0, 550.0]])
    nominal = StaticMap.from_config(recalibrate(CONFIG))(inputs)
    for value in (CONFIG[name].low, CONFIG[name].high):
        assert value is not None
        changed = replace(VARIANTS["drift opposite"], values={name: value}).config(CONFIG)
        np.testing.assert_allclose(StaticMap.from_config(changed)(inputs), nominal)
