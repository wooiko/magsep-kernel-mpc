from dataclasses import replace

import numpy as np
import pytest

from magsep import StaticMap, load_config
from magsep.adaptation import (
    ADAPTATIONS,
    AdaptationSettings,
    AdaptiveController,
    Level,
    Supervisor,
    SvrFilter,
    adaptive_kmpc,
    anomaly_probability,
    run_check,
    samples_inside,
)
from magsep.identification import TRAINING_SAMPLES, identify, rmse, steady_state_data
from magsep.kmpc import kmpc
from magsep.mpc import DynamicPredictor
from magsep.process import Disturbances, Process
from magsep.simulation import simulate
from magsep.statics import Array

CONFIG = load_config()
STATICS = StaticMap.from_config(CONFIG)
START = np.array([0.154, 1400.0, 400.0])
NOMINAL = STATICS(START)
DATA = steady_state_data(CONFIG, 1)[:TRAINING_SAMPLES]
MODEL, _ = identify(DATA)
NOISE = rmse(MODEL.loo_errors)
VARIANTS = pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])


def adaptive(
    parts: str, dynamic: bool = True, settings: AdaptationSettings | None = None
) -> AdaptiveController:
    return adaptive_kmpc(
        CONFIG, MODEL, DATA, dynamic=dynamic, parts=ADAPTATIONS[parts], adaptation=settings
    )


def feed(controller: AdaptiveController, reading: Array) -> None:
    """One step at a constant input."""
    controller.command(np.asarray(reading), START, NOMINAL)


def small_model() -> tuple[object, AdaptiveController, Array]:
    """Trained on a corner of the range, with a point far outside it."""
    data = samples_inside(CONFIG, 1, np.array([1240.0, 200.0]), np.array([1320.0, 300.0]), 200)
    model, _ = identify(data)
    # Fixed hyperparameters, so the variance does not depend on the selection.
    model = type(model).fit(data.inputs, data.measured, 2.0, [0.01, 0.1])
    controller = adaptive_kmpc(CONFIG, model, data, dynamic=False, parts=ADAPTATIONS["full"])
    return model, controller, np.array([0.154, 1500.0, 580.0])


# --- Filter


def test_svr_filter_measures_the_distance_to_the_true_output() -> None:
    judge = SvrFilter(DATA.inputs, DATA.measured, MODEL, NOISE)
    residual = judge.residual(START, NOMINAL + np.array([5.0, -10.0]))
    assert residual == pytest.approx([5.0, -10.0], abs=0.4 * NOISE.max())


def test_svr_hardly_moves_with_outliers_in_its_data() -> None:
    dirty = DATA.measured.copy()
    dirty[::10] += [15.0, -40.0]
    clean, robust = (
        SvrFilter(DATA.inputs, y, MODEL, NOISE).residual(START, NOMINAL)
        for y in (DATA.measured, dirty)
    )
    mean_shift = np.array([1.5, 4.0])  # what least squares would take over
    assert np.all(np.abs(robust - clean) < 0.5 * mean_shift)


def test_single_anomaly_is_kept_from_control_and_from_the_window() -> None:
    controller = adaptive("filter")
    feed(controller, NOMINAL)
    plan = controller.controller.plan
    assert plan is not None
    before = plan.correction
    feed(controller, NOMINAL + np.array([8.0, 0.0]))
    assert not controller.steps[-1].accepted
    assert controller.controller.plan is not None
    assert np.array_equal(controller.controller.plan.correction, before)
    assert controller._outputs[-1] == pytest.approx(NOMINAL)


@pytest.mark.parametrize("output", [0, 1])
def test_either_output_makes_an_anomaly(output: int) -> None:
    for size, accepted in ((2.0, True), (3.0, False)):
        controller = adaptive("filter")
        feed(controller, NOMINAL + size * NOISE * np.eye(2)[output])
        assert controller.steps[-1].accepted is accepted


@pytest.mark.parametrize("length", [3, 5])
def test_consecutive_anomalies_become_a_jump(length: int) -> None:
    controller = adaptive("filter", settings=AdaptationSettings(jump_length=length))
    new_level = NOMINAL + np.array([-7.0, 0.0])
    for _ in range(length):
        feed(controller, new_level)
    assert [s.accepted for s in controller.steps] == [False] * (length - 1) + [True]
    assert [s.jump for s in controller.steps] == [False] * (length - 1) + [True]
    assert controller.model.predict(START) == pytest.approx(new_level, abs=0.6)
    # The old data moved with the level, so the shape of the map is kept.
    assert controller.model.jacobian(START) == pytest.approx(
        MODEL.jacobian(START), rel=0.1, abs=1e-3
    )
    feed(controller, new_level)
    assert controller.steps[-1].accepted and not controller.steps[-1].jump


def test_interrupted_anomalies_are_not_a_jump() -> None:
    controller = adaptive("filter")
    for _ in range(3):
        for _ in range(4):
            feed(controller, NOMINAL + np.array([-7.0, 0.0]))
        feed(controller, NOMINAL)
    assert not any(s.jump for s in controller.steps)
    assert sum(s.accepted for s in controller.steps) == 3


def test_window_without_filter_takes_everything() -> None:
    controller = adaptive("window")
    feed(controller, NOMINAL + np.array([20.0, 0.0]))
    assert controller.steps[-1].accepted
    assert controller._outputs[-1] == pytest.approx(NOMINAL + np.array([20.0, 0.0]))


def test_anomaly_probability_matches_sampling() -> None:
    rng = np.random.default_rng(0)
    noise = rng.multivariate_normal([0, 0], [[1, -0.55], [-0.55, 1]], 200_000)
    sampled = float(np.mean(np.any(np.abs(noise) > 2.5, axis=1)))
    assert anomaly_probability(CONFIG) == pytest.approx(sampled, abs=0.002)


# --- Window


def test_window_keeps_the_newest_samples_and_refits_periodically() -> None:
    controller = adaptive("window", settings=AdaptationSettings(window=100, refit_period=10))
    assert np.array_equal(controller._outputs, DATA.measured[-100:])
    for i in range(120):
        feed(controller, NOMINAL + np.array([0.001 * i, 0.0]))
    assert len(controller._outputs) == 100
    assert controller._outputs[:, 0] == pytest.approx(NOMINAL[0] + 0.001 * np.arange(20, 120))
    assert np.flatnonzero([s.refitted for s in controller.steps]).tolist() == list(
        range(9, 120, 10)
    )
    assert controller.controller.model is controller.model
    assert controller.model.bandwidth == MODEL.bandwidth
    assert np.array_equal(controller.model.ridge, MODEL.ridge)


def test_window_follows_a_change_of_the_level() -> None:
    controller = adaptive("window")
    for _ in range(300):
        feed(controller, NOMINAL + np.array([-1.0, -3.0]))
    change = controller.model.predict(START) - MODEL.predict(START)
    assert np.all(change / [-1.0, -3.0] > 0.7) and np.all(change / [-1.0, -3.0] < 1.3)


def test_readings_are_paired_with_the_lagged_input() -> None:
    controller = adaptive("window")
    lag = DynamicPredictor(120.0, 120.0, 60.0)
    rng = np.random.default_rng(0)
    for _ in range(9):
        u = START + rng.uniform([0, -50, -50], [0, 50, 50])
        controller.command(NOMINAL, u, NOMINAL)
        assert controller._inputs[-1] == pytest.approx(lag.update(u))


@VARIANTS
def test_new_model_brings_its_own_past(dynamic: bool) -> None:
    """After a jump the prediction starts from the new level, not from old outputs."""
    controller = adaptive("filter", dynamic)
    for reading in [NOMINAL] * 10 + [NOMINAL + np.array([-7.0, 0.0])] * 5:
        feed(controller, reading)
    assert controller.steps[-1].jump
    plan = controller.controller.plan
    assert plan is not None
    assert plan.correction == pytest.approx([0, 0], abs=0.6)


# --- Supervisor and R(k)


def test_supervisor_rises_at_once_and_returns_after_several_steps() -> None:
    supervisor = Supervisor(1.0, 3.0, 4)
    ratios = [0.5, 1.5, 0.5, 0.5, 0.5, 1.5, 0.5, 0.5, 0.5, 0.5, 4.0]
    levels = [supervisor.update(r) for r in ratios]
    assert levels == [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 2]


def test_supervisor_falls_to_the_highest_level_seen_while_waiting() -> None:
    supervisor = Supervisor(1.0, 3.0, 3)
    levels = [supervisor.update(r) for r in [5.0, 0.5, 2.0, 0.5, 0.5, 0.5, 0.5]]
    assert levels == [2, 2, 2, 1, 1, 1, 0]


def test_threshold_itself_is_below() -> None:
    supervisor = Supervisor(1.0, 3.0, 1)
    assert [supervisor.update(r) for r in (1.0, 3.0)] == [Level.NORMAL, Level.CAUTION]


@pytest.mark.parametrize("parts", ["full", "full-additive"])
def test_move_penalty_formulas(parts: str) -> None:
    controller = adaptive(parts)
    r0 = np.array([0.0, 1 / 20**2, 1 / 50**2])
    assert controller._move_penalty(0.0) == pytest.approx(r0)
    at_fallback = controller._move_penalty(3.0)
    if parts == "full":
        assert at_fallback == pytest.approx(2 * r0)
    else:
        assert at_fallback == pytest.approx(r0 + np.array([0, 1 / 20**2, 1 / 20**2]))


def test_unknown_region_raises_the_level_and_the_penalty() -> None:
    _, controller, outside = small_model()
    inside = np.array([0.154, 1280.0, 250.0])
    controller.command(STATICS(inside), inside, STATICS(inside))
    assert controller.steps[-1].level is Level.NORMAL
    base = controller._base_penalty
    normal = controller.controller.move_penalty
    assert np.all(normal[1:] < 1.1 * base[1:])
    controller.controller.plan = None  # the path then starts at the new input
    controller.command(STATICS(outside), outside, STATICS(outside))
    step = controller.steps[-1]
    assert step.level is Level.FALLBACK and step.ratio > 3
    assert not step.initial_model  # it does not know the region either
    assert np.all(controller.controller.move_penalty[1:] > 2 * base[1:])


def test_filter_is_more_tolerant_where_the_model_is_uncertain() -> None:
    _, controller, outside = small_model()
    limit = 4 * controller._noise
    for point, accepted in ((np.array([0.154, 1280.0, 250.0]), False), (outside, True)):
        assert controller._filter is not None
        reading = STATICS(outside) * 0 + limit - controller._filter.residual(point, np.zeros(2))
        assert controller._take(point, reading)[0] is accepted
        controller._streak = []


def test_initial_model_returns_when_the_window_forgot_the_region() -> None:
    controller = adaptive("full", dynamic=False)
    narrow = samples_inside(CONFIG, 2, np.array([1240.0, 200.0]), np.array([1312.0, 300.0]), 200)
    controller._inputs, controller._outputs = narrow.inputs, narrow.measured
    controller._refit(True)
    controller._filter = None  # only the choice of the model is tested
    far = np.array([0.154, 1500.0, 580.0])
    controller.command(STATICS(far), far, STATICS(far))
    step = controller.steps[-1]
    assert step.level is Level.FALLBACK and step.initial_model
    assert controller.controller.model is MODEL
    # New readings teach the window model, and it takes over after the return delay.
    for _ in range(30):
        controller.command(STATICS(far), far, STATICS(far))
        controller.controller.plan = None
    assert controller.steps[-1].level is Level.NORMAL
    assert not controller.steps[-1].initial_model


# --- Closed loop


@VARIANTS
def test_offset_is_removed_with_adaptation(dynamic: bool) -> None:
    disturbances = Disturbances.none(200).with_flow_step(20, 60.0)
    process = Process(CONFIG, disturbances, 1)
    run = simulate(process, adaptive("full", dynamic), NOMINAL, noisy=False)
    assert run.clean[-1] == pytest.approx(NOMINAL, abs=0.1)


def test_filter_finds_large_outliers_in_closed_loop() -> None:
    outlier = np.zeros(100)
    outlier[10::10] = 60.0  # nearly always beyond the threshold
    disturbances = replace(Disturbances.none(100), outlier=outlier)
    check = run_check(Process(CONFIG, disturbances, 3), adaptive("full"), NOMINAL)
    rejected = check.column("accepted")[1:] == 0
    assert np.mean(rejected[outlier[:-1] > 0]) > 0.8
    assert np.mean(rejected[outlier[:-1] == 0]) < 0.08


def test_controller_without_events_equals_plain_kmpc() -> None:
    """Before the first refit only R(k) may differ, and it is off here."""
    plain, filtered = kmpc(CONFIG, MODEL, dynamic=True), adaptive("filter")
    for _ in range(9):
        a = plain.command(NOMINAL + 0.5, START, NOMINAL)
        assert np.array_equal(a, filtered.command(NOMINAL + 0.5, START, NOMINAL))


def test_wrong_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="lengths"):
        AdaptationSettings(jump_length=0)
    with pytest.raises(ValueError, match="thresholds"):
        AdaptationSettings(caution=3.0)
