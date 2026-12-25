import math

import numpy as np
import pytest

from magsep import Config, StaticMap, load_config
from magsep.process import Disturbances, Process, SolidsLoad, reachable_grade
from magsep.validation import MAGNETITE_FE, recovery_noise

CONFIG = load_config()
START = np.array([CONFIG[n].value for n in ("magnetic_field", "pulp_density", "feed_flow")])
STEP = START + np.array([0.0, 0.0, 50.0])
STATICS = StaticMap.from_config(CONFIG)


def run(process: Process, command: np.ndarray, name: str = "clean") -> np.ndarray:
    return np.array([getattr(process.step(command), name) for _ in range(len(process))])


def test_steady_state_holds() -> None:
    process = Process(CONFIG, Disturbances.none(20), 1)
    expected = STATICS(START)
    assert process.initial.clean == pytest.approx(expected)
    assert run(process, START) == pytest.approx(np.tile(expected, (20, 1)))


@pytest.mark.parametrize("dead_time", [60.0, 90.0, 120.0, 150.0, 180.0])
@pytest.mark.parametrize("lag", [30.0, 120.0, 480.0])
def test_step_response_matches_the_analytic_one(dead_time: float, lag: float) -> None:
    config = CONFIG.with_values(dead_time=dead_time, time_constant=lag)
    process = Process(config, Disturbances.none(30), 1)
    start, target = STATICS(START), STATICS(STEP)
    time = 60.0 * np.arange(1, 31)
    share = np.where(time > dead_time, 1 - np.exp(-(time - dead_time) / lag), 0.0)
    assert run(process, STEP) == pytest.approx(start + share[:, None] * (target - start))


def test_dead_time_does_not_delay_the_process_output() -> None:
    process = Process(CONFIG, Disturbances.none(3), 1)
    first = process.step(STEP)
    assert first.clean == pytest.approx(process.initial.clean)
    share = 1 - math.exp(-60 / 120)
    assert first.output == pytest.approx(STATICS(START) + share * (STATICS(STEP) - STATICS(START)))


def test_actuators_limit_moves_and_range() -> None:
    process = Process(CONFIG, Disturbances.none(12), 1)
    applied = run(process, np.array([0.1, 2000.0, 0.0]), "applied")
    assert applied[0] == pytest.approx([0.154, 1420.0, 350.0])  # induction cannot move
    assert applied[-1] == pytest.approx([0.154, 1530.0, 200.0])


def test_three_input_option_moves_the_induction() -> None:
    process = Process(CONFIG.with_values(field_move_limit=0.005), Disturbances.none(1), 1)
    assert process.step([0.18, 1400.0, 400.0]).applied[0] == pytest.approx(0.159)


def test_flow_disturbance_acts_after_the_actuator() -> None:
    process = Process(CONFIG, Disturbances.none(40).with_flow_step(5, 100.0), 1)
    samples = [process.step(START) for _ in range(40)]
    assert samples[4].actual[2] == 400.0
    assert samples[5].actual[2] == 500.0
    assert all(sample.applied[2] == 400.0 for sample in samples)
    assert samples[-1].clean == pytest.approx(STATICS([*START[:2], 500.0]), abs=1e-4)


def test_noise_has_the_configured_covariance() -> None:
    n = 20_000
    process = Process(CONFIG, Disturbances.none(n), 7)
    samples = [process.step(START) for _ in range(n)]
    noise = np.array([sample.measured - sample.clean for sample in samples])
    assert noise.mean(axis=0) == pytest.approx([0, 0], abs=0.15)
    assert noise.std(axis=0) == pytest.approx([1.5, 4.2], rel=0.03)
    assert np.corrcoef(noise.T)[0, 1] == pytest.approx(-0.55, abs=0.03)
    lagged = np.corrcoef(noise[1:, 0], noise[:-1, 0])[0, 1]
    assert lagged == pytest.approx(0, abs=0.03)


def test_noise_does_not_depend_on_the_controller() -> None:
    def errors(command: np.ndarray, seed: int) -> np.ndarray:
        process = Process(CONFIG, Disturbances.none(20), seed)
        samples = [process.step(command) for _ in range(20)]
        return np.array([sample.measured - sample.clean for sample in samples])

    assert errors(START, 3) == pytest.approx(errors(STEP, 3))
    assert not np.allclose(errors(START, 3), errors(START, 4))


def test_linear_drift_reaches_its_size() -> None:
    config = CONFIG.with_values(time_constant=30.0)
    disturbances = Disturbances.none(481).with_linear_drift(-4.0, 6.5)
    assert disturbances.drift[240] == pytest.approx([-2.0, 3.25])
    clean = run(Process(config, disturbances, 1), START)
    assert clean[-1] - STATICS(START) == pytest.approx([-4.0, 6.5], abs=0.1)


def test_ore_change_moves_the_process_to_the_new_map() -> None:
    disturbances = Disturbances.none(60, "M").with_ore(10, "Q")
    clean = run(Process(CONFIG, disturbances, 1), START)
    assert clean[9] == pytest.approx(StaticMap.from_config(CONFIG, "M")(START))
    assert clean[-1] == pytest.approx(StaticMap.from_config(CONFIG, "Q")(START), abs=1e-3)


@pytest.mark.parametrize("seed", range(5))
def test_sensor_faults_are_placed_as_asked(seed: int) -> None:
    d = Disturbances.none(240).with_sensor_faults(
        CONFIG, np.random.default_rng(seed), outliers=50, stuck_episodes=4
    )
    assert np.count_nonzero(d.outlier) == 50
    assert not np.any(d.stuck & (d.outlier > 0))
    edges = np.flatnonzero(np.diff(np.r_[False, d.stuck, False].astype(int)))
    assert np.diff(edges.reshape(-1, 2)).ravel().tolist() == [6] * 4


def test_faults_that_do_not_fit_are_rejected() -> None:
    rng = np.random.default_rng(0)
    for outliers, episodes in ((0, 3), (5, 1), (-1, 0)):
        with pytest.raises(ValueError, match="do not fit"):
            Disturbances.none(10).with_sensor_faults(
                CONFIG, rng, outliers=outliers, stuck_episodes=episodes
            )


def test_stuck_sensor_repeats_the_last_reading() -> None:
    plain = Disturbances.none(30)
    faulty = plain.with_sensor_faults(CONFIG, np.random.default_rng(2), stuck_episodes=1)
    healthy = run(Process(CONFIG, plain, 1), STEP, "measured")
    measured = run(Process(CONFIG, faulty, 1), STEP, "measured")
    start = int(np.argmax(faulty.stuck))
    assert start > 0
    assert np.all(measured[start : start + 6] == measured[start - 1])
    assert measured[~faulty.stuck] == pytest.approx(healthy[~faulty.stuck])


def test_outliers_have_the_configured_scale_and_touch_only_their_steps() -> None:
    n = 20_000
    plain = Disturbances.none(n)
    faulty = plain.with_sensor_faults(CONFIG, np.random.default_rng(2), outliers=n // 2)
    shock = run(Process(CONFIG, faulty, 1), START, "measured") - run(
        Process(CONFIG, plain, 1), START, "measured"
    )
    hit = faulty.outlier > 0
    assert np.all(shock[~hit] == 0)
    assert shock[hit].std(axis=0) == pytest.approx([4.5 * 1.5, 4.5 * 4.2], rel=0.03)


def test_load_is_reported_against_the_rated_capacity() -> None:
    load = SolidsLoad(CONFIG)
    limit = load.max_flow(1530.0)
    assert load.per_drum(1530.0, limit) == pytest.approx(160.0)
    for flow, expected in ((limit - 1, False), (limit + 1, True)):
        process = Process(CONFIG, Disturbances.none(1), 1, [0.154, 1530.0, flow])
        assert process.initial.overloaded is expected
    assert Process(CONFIG, Disturbances.none(1), 1).initial.overloaded is False


def test_reachable_grade_brackets_the_operating_point() -> None:
    low, high = reachable_grade(CONFIG)
    assert low < 66.0 < high
    assert high == pytest.approx(STATICS.grade(0.154, 1400.0, 600.0))


def test_outputs_stay_physical() -> None:
    for sign in (-1, 1):
        disturbances = Disturbances.none(200).with_linear_drift(sign * 50.0, sign * 100.0)
        output = run(Process(CONFIG, disturbances, 1), START, "output")
        assert output[:, 0].min() >= 57.0 and output[:, 0].max() <= MAGNETITE_FE
        assert output[:, 1].min() >= 0.0 and output[:, 1].max() <= 100.0


def test_misuse_is_rejected() -> None:
    process = Process(CONFIG, Disturbances.none(1), 1)
    with pytest.raises(ValueError, match="finite"):
        process.step([math.nan, 1400.0, 400.0])
    process.step(START)
    with pytest.raises(IndexError):
        process.step(START)
    with pytest.raises(ValueError, match="outside the input range"):
        Process(CONFIG, Disturbances.none(1), 1, [0.154, 1600.0, 400.0])
    with pytest.raises(ValueError, match="no feed"):
        Process(CONFIG, Disturbances.none(1).with_flow_step(0, -400.0), 1).step(START)
    with pytest.raises(ValueError, match="unknown ore"):
        Disturbances.none(3, "X")


def test_config_is_not_changed_by_with_values() -> None:
    changed: Config = CONFIG.with_values(dead_time=60.0)
    assert (changed["dead_time"].value, CONFIG["dead_time"].value) == (60.0, 120.0)


def test_noise_size_over_the_operating_range() -> None:
    """The constant recovery noise is a simplification; keep the size of the error known."""
    error = CONFIG["grade_noise_std"].value / 66
    noise = [recovery_noise(57.0, 66.0, r, error)[0] for r in (0.7, 0.8, 0.9)]
    assert noise == pytest.approx([6.2, 4.2, 2.1], abs=0.05)
