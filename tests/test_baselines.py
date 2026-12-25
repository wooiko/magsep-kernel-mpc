from collections.abc import Callable

import numpy as np
import pytest

from magsep import StaticMap, load_config
from magsep.adaptation import AdaptiveController
from magsep.identification import TRAINING_SAMPLES, Dataset, steady_state_data
from magsep.kmpc import make_predictor
from magsep.methods import BASELINES, METHODS, Builder, mpc_settings
from magsep.models import GreyBox
from magsep.mpc import Limits, PredictiveController, Settings
from magsep.nmpc import NonlinearController
from magsep.pid import GAIN_RANGE, LoopModel, PidController, PidSettings
from magsep.process import Disturbances, Process
from magsep.simulation import simulate
from magsep.statics import Array

CONFIG = load_config()
STATICS = StaticMap.from_config(CONFIG)
LIMITS = Limits.from_config(CONFIG)
START = np.array([0.154, 1400.0, 400.0])
NOMINAL = STATICS(START)
DATA = steady_state_data(CONFIG, 1)[:TRAINING_SAMPLES]
CLEAN = Dataset(DATA.inputs, DATA.clean, DATA.clean)
LOOPS = LoopModel.fit(CLEAN)
SIMC = PidSettings.simc(120.0, 120.0, 60.0)


@pytest.fixture(scope="module")
def builders() -> dict[str, Builder]:
    return {name: method.prepare(CONFIG, DATA) for name, method in BASELINES.items()}


def pid(settings: PidSettings = SIMC, tracking: float = 0.0) -> PidController:
    lag = make_predictor(CONFIG, dynamic=True)
    return PidController(LOOPS, LIMITS, settings, 60.0, tracking=tracking, input_lag=lag)


# --- Every baseline


@pytest.mark.parametrize("name", BASELINES)
def test_offset_is_removed_after_a_flow_disturbance(
    name: str, builders: dict[str, Builder]
) -> None:
    disturbances = Disturbances.none(400).with_flow_step(20, 100.0)
    controller = builders[name](BASELINES[name].defaults())
    run = simulate(Process(CONFIG, disturbances, 1), controller, NOMINAL, noisy=False)
    assert run.clean[-1] == pytest.approx(NOMINAL, abs=0.05)


@pytest.mark.parametrize("name", BASELINES)
def test_commands_stay_within_the_ranges(name: str, builders: dict[str, Builder]) -> None:
    controller = builders[name](BASELINES[name].defaults())
    reference = np.where(np.arange(80)[:, None] < 40, [70.0, 55.0], [60.0, 96.0])
    process = Process(CONFIG, Disturbances.none(80), 3)
    sample = process.initial
    for setpoint in reference:
        command = controller.command(sample.measured, sample.applied, setpoint)
        assert np.all((command >= LIMITS.input_low) & (command <= LIMITS.input_high))
        assert command[0] == START[0]
        sample = process.step(command)


@pytest.mark.parametrize("name", BASELINES)
def test_a_builder_gives_independent_controllers(name: str, builders: dict[str, Builder]) -> None:
    values = BASELINES[name].defaults()
    first, second = (
        simulate(Process(CONFIG, Disturbances.none(30), 5), builders[name](values), NOMINAL)
        for _ in range(2)
    )
    assert np.array_equal(first.applied, second.applied)


def test_predictive_methods_share_one_search_space() -> None:
    spaces = {m.space for name, m in METHODS.items() if "pid" not in name}
    assert len(spaces) == 1
    assert len(METHODS) == 5 + 2 * 5


def test_default_values_are_the_starting_settings() -> None:
    settings, start = mpc_settings(METHODS["kmpc-static"].defaults()), Settings()
    assert settings.horizon == start.horizon
    assert np.array_equal(settings.output_weight, start.output_weight)
    assert np.array_equal(settings.move_factor, np.ones(3))


def test_tuned_move_penalty_reaches_the_adaptive_controller() -> None:
    values = METHODS["kmpc-dynamic-full"].defaults() | {"density_move_factor": 4.0}
    controller = METHODS["kmpc-dynamic-full"].prepare(CONFIG, DATA)(values)
    assert isinstance(controller, AdaptiveController)
    assert controller.controller.move_penalty == pytest.approx([0, 1e-2, 4e-4])


# --- PID


def test_simc_settings() -> None:
    """Kc K = T / (2 theta), Ti = min(T, 8 theta) with theta = 120 + 30 s."""
    assert SIMC.gain == pytest.approx([0.4, 0.4])
    assert SIMC.integral_time == pytest.approx([120.0, 120.0])


def test_loop_model_finds_gains_and_the_density_of_the_highest_grade() -> None:
    assert LOOPS.best_density(1240.0, 1530.0) == pytest.approx(1400.0, abs=0.5)
    assert LOOPS.gains(np.array([0.154, 1300.0, 400.0])) == pytest.approx([0.036, -0.068], rel=0.05)


def test_pid_is_the_textbook_law() -> None:
    settings = PidSettings(np.array([0.3, 0.2]), np.array([240.0, 300.0]), np.array([60.0, 30.0]))
    controller = pid(settings)
    u0 = np.array([0.154, 1320.0, 400.0])
    first, second = NOMINAL + np.array([-0.05, 0.4]), NOMINAL + np.array([-0.08, 0.1])
    gain = settings.gain / controller.gains
    one = controller.command(first, u0, NOMINAL)
    e1, e2 = NOMINAL - first, NOMINAL - second
    share = 60 / settings.integral_time
    assert one[1:] == pytest.approx(u0[1:] + gain * e1 * (1 + share))
    two = controller.command(second, one, NOMINAL)
    lag = settings.derivative_time / 8
    derivative = gain * settings.derivative_time * (first - second) / (lag + 60)
    assert two[1:] == pytest.approx(u0[1:] + gain * (e2 + share * (e1 + e2)) + derivative)


def test_density_stays_on_the_low_side_of_the_maximum() -> None:
    run = simulate(Process(CONFIG, Disturbances.none(60), 1), pid(), [69.0, 80.0], noisy=False)
    assert run.applied[:, 1].max() <= 1400.5


def test_integral_does_not_wind_up_at_a_limit() -> None:
    """After a long time with an unreachable setpoint the flow leaves its limit at once."""
    reference = np.where(np.arange(120)[:, None] < 80, [66.0, 99.0], [66.0, 80.0])
    run = simulate(Process(CONFIG, Disturbances.none(120), 1), pid(), reference, noisy=False)
    assert run.applied[79, 2] == pytest.approx(200.0)
    assert run.applied[81, 2] > 210.0


def test_recursive_least_squares_equals_the_fit_to_all_data() -> None:
    half = DATA[:200]
    model = LoopModel.fit(half)
    for u, y in zip(DATA.inputs[200:], DATA.measured[200:], strict=True):
        model = model.updated(u, y, np.zeros((5, 5)))
    points = DATA.inputs[:20]
    both = LoopModel.fit(DATA)
    for point in points:
        assert model.gains(point) == pytest.approx(both.gains(point), rel=1e-6)
    assert model.best_density(1240, 1530) == pytest.approx(both.best_density(1240, 1530))


def test_adaptive_gain_follows_the_curve_and_stays_in_its_range() -> None:
    controller = pid(tracking=1e-3)
    for density in (1250.0, 1390.0):
        u = np.array([0.154, density, 400.0])
        for _ in range(30):
            controller.command(STATICS(u), u, NOMINAL)
        ratio = controller.gains[0] / pid().gains[0]
        assert 1 / GAIN_RANGE <= ratio <= GAIN_RANGE
        assert ratio > 1.5 if density < 1300 else ratio == pytest.approx(1 / GAIN_RANGE)


def test_adaptive_model_follows_a_change_of_ore() -> None:
    other = StaticMap.from_config(CONFIG, "Q")
    controller = pid(tracking=0.1)
    rng = np.random.default_rng(1)
    for _ in range(300):
        u = np.array([0.154, rng.uniform(1250, 1520), rng.uniform(250, 550)])
        for _ in range(12):  # long enough for the lag to settle
            controller._follow(u, other(u))
    assert controller.best_density == pytest.approx(1450.0, abs=3.0)


def test_wrong_pid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="integral times"):
        PidSettings(np.array([1.0, 1.0]), np.array([0.0, 1.0]), np.zeros(2))
    with pytest.raises(ValueError, match="tracking"):
        PidController(LOOPS, LIMITS, SIMC, 60.0, tracking=0.1)


# --- NMPC


def nonlinear(settings: Settings) -> NonlinearController:
    return NonlinearController(
        GreyBox.fit(CLEAN), make_predictor(CONFIG, dynamic=True), LIMITS, settings
    )


def feasible(applied: Array) -> Callable[[Array], bool]:
    def check(inputs: Array) -> bool:
        moves = np.abs(np.diff(np.vstack([applied, inputs]), axis=0))
        inside = np.all((inputs >= LIMITS.input_low) & (inputs <= LIMITS.input_high))
        return bool(inside and np.all(moves <= LIMITS.move + 1e-9))

    return check


def test_nonlinear_plan_is_a_local_minimum() -> None:
    settings = Settings(move_factor=np.array([1.0, 0.01, 0.01]))
    controller = nonlinear(settings)
    applied, reference = np.array([0.154, 1300.0, 300.0]), STATICS([0.154, 1370.0, 450.0])
    controller.command(STATICS(applied), applied, reference)
    plan = controller.plan
    assert plan is not None and feasible(applied)(plan.inputs)
    cost, outputs = controller.objective(plan.inputs, applied, plan.correction, reference)
    assert cost == pytest.approx(plan.cost) and outputs == pytest.approx(plan.outputs)
    rng = np.random.default_rng(1)
    tried = 0
    for _ in range(1000):
        moves = np.zeros((10, 3))
        moves[:3, 1:] = rng.normal(0, [1.0, 2.5], (3, 2)) * rng.choice([0.1, 1.0])
        other = plan.inputs + moves.cumsum(axis=0)
        if feasible(applied)(other):
            tried += 1
            other_cost, _ = controller.objective(other, applied, plan.correction, reference)
            assert other_cost > cost - 1e-7
    assert tried > 20


def test_nonlinear_plan_is_never_worse_than_one_linearization() -> None:
    settings = Settings(move_factor=np.array([1.0, 0.01, 0.01]))
    once = PredictiveController(
        GreyBox.fit(CLEAN), make_predictor(CONFIG, dynamic=True), LIMITS, settings
    )
    better: list[bool] = []
    for density in (1260.0, 1320.0, 1395.0, 1480.0):
        applied, reference = np.array([0.154, density, 300.0]), STATICS([0.154, 1340.0, 500.0])
        exact = nonlinear(settings)
        exact.command(STATICS(applied), applied, reference)
        once.plan, once.predictor = None, make_predictor(CONFIG, dynamic=True)
        once.command(STATICS(applied), applied, reference)
        assert once.plan is not None and exact.plan is not None
        cost, _ = exact.objective(once.plan.inputs, applied, once.plan.correction, reference)
        assert exact.plan.cost <= cost + 1e-9
        better.append(exact.plan.cost < cost - 1e-4)
    assert any(better)
