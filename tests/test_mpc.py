import numpy as np
import pytest
from numpy.typing import ArrayLike

from magsep import StaticMap, load_config, mpc
from magsep.identification import TRAINING_SAMPLES, identify, steady_state_data
from magsep.kmpc import curvature, kmpc, run_check
from magsep.mpc import DynamicPredictor, Limits, PredictiveController, Settings, StaticPredictor
from magsep.process import Disturbances, Process
from magsep.simulation import simulate
from magsep.statics import Array

CONFIG = load_config()
STATICS = StaticMap.from_config(CONFIG)
LIMITS = Limits.from_config(CONFIG)
START = np.array([0.154, 1400.0, 400.0])
NOMINAL = STATICS(START)
MODEL, _ = identify(steady_state_data(CONFIG, 1)[:TRAINING_SAMPLES])
VARIANTS = pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])


class Linear:
    """y = y0 + G (u - u0)."""

    gain = np.array([[0.0, 0.01, 0.005], [0.0, 0.016, -0.07]])

    def predict(self, inputs: ArrayLike, /) -> Array:
        return np.asarray(NOMINAL + (np.asarray(inputs) - START) @ self.gain.T)

    def jacobian(self, inputs: ArrayLike, /) -> Array:
        return np.broadcast_to(self.gain, (*np.shape(inputs)[:-1], 2, 3))


@pytest.mark.parametrize("dead_time", [60.0, 90.0, 120.0, 180.0])
def test_dynamic_prediction_matches_the_process(dead_time: float) -> None:
    config = CONFIG.with_values(dead_time=dead_time)
    process = Process(config, Disturbances.none(30), 1)
    predictor = DynamicPredictor(dead_time, config["time_constant"].value, 60.0)
    predictor.update(STATICS(START))
    rng = np.random.default_rng(1)
    inputs = START + rng.uniform([0, -20, -50], [0, 20, 50], (30, 3)).cumsum(axis=0) / 3
    for u in inputs[:15]:
        sample = process.step(u)
        assert predictor.update(STATICS(sample.applied)) == pytest.approx(sample.clean)
    weights, free = predictor.response(15)
    future = [process.step(u) for u in inputs[15:]]
    targets = STATICS(np.array([s.applied for s in future]))
    assert free + weights @ targets == pytest.approx(np.array([s.clean for s in future]))


def test_first_move_shows_after_the_dead_time() -> None:
    predictor = DynamicPredictor(120.0, 120.0, 60.0)
    with pytest.raises(RuntimeError):
        predictor.response(10)
    predictor.update(NOMINAL)
    weights, _ = predictor.response(10)
    assert np.all(weights[:2] == 0) and weights[2, 0] > 0


def test_move_equals_the_closed_form_when_no_limit_is_active() -> None:
    """One move, one step ahead: du = (G'QG + R)^-1 G'Q (r - y), Q doubled by the terminal term."""
    controller = PredictiveController(Linear(), StaticPredictor(), LIMITS, Settings(1, 1))
    measured, reference = NOMINAL + np.array([0.3, -1.0]), NOMINAL + np.array([0.5, 2.0])
    u = controller.command(measured, START, reference)
    gain, q = Linear.gain[:, 1:], 2 * np.diag([1 / 144, 1 / 1600])
    r = np.diag([1 / 20**2, 1 / 50**2])
    expected = np.linalg.solve(gain.T @ q @ gain + r, gain.T @ q @ (reference - measured))
    assert u[1:] - START[1:] == pytest.approx(expected, rel=1e-4)
    assert u[0] == START[0]
    assert controller.plan is not None
    assert controller.plan.correction == pytest.approx([0.3, -1.0])


def test_default_move_penalty_is_the_inverse_square_of_the_move_limit() -> None:
    assert LIMITS.move_penalty() == pytest.approx([0, 2.5e-3, 4e-4])
    three = Limits.from_config(CONFIG.with_values(field_move_limit=0.005))
    assert three.move_penalty()[0] == pytest.approx(40_000)


@VARIANTS
def test_hard_limits_hold_and_the_actuator_changes_nothing(dynamic: bool) -> None:
    controller = kmpc(CONFIG, MODEL, dynamic=dynamic)
    controller.move_penalty = controller.move_penalty / 1000  # aggressive, so limits are active
    reference = np.where(np.arange(120)[:, None] < 60, [70.0, 55.0], [60.0, 96.0])
    process = Process(CONFIG, Disturbances.none(120), 3)
    check = run_check(process, controller, reference, noisy=True)
    applied = np.vstack([START, check.trajectory.applied])
    moves = np.abs(np.diff(applied, axis=0))
    assert np.all(moves <= LIMITS.move + 1e-9)
    assert np.all((applied >= LIMITS.input_low) & (applied <= LIMITS.input_high))
    assert np.any(moves[:, 2] > 49.9) and applied[:, 2].min() < 201 and applied[:, 2].max() > 599
    assert np.array([p.inputs[0] for p in check.plans]) == pytest.approx(applied[1:], abs=1e-9)
    assert {p.solver for p in check.plans} == {"osqp"}


@VARIANTS
def test_soft_limit_keeps_the_grade_near_the_requirement(dynamic: bool) -> None:
    """The setpoint asks for less than the required 65 % Fe."""
    final = []
    for soft_weight in (1e-9, 100.0):
        controller = kmpc(
            CONFIG, MODEL, dynamic=dynamic, settings=Settings(soft_weight=soft_weight)
        )
        process = Process(CONFIG, Disturbances.none(200), 1, [0.154, 1300.0, 300.0])
        run = simulate(process, controller, STATICS([0.154, 1280.0, 300.0]), noisy=False)
        final.append(run.clean[-1, 0])
    assert final[0] < 63.5
    assert final[1] == pytest.approx(65.0, abs=0.15)


@VARIANTS
def test_correction_removes_the_offset_after_a_flow_disturbance(dynamic: bool) -> None:
    disturbances = Disturbances.none(240).with_flow_step(20, 100.0)
    controller = kmpc(CONFIG, MODEL, dynamic=dynamic)
    run = simulate(Process(CONFIG, disturbances, 1), controller, NOMINAL, noisy=False)
    assert np.abs(run.clean[:30] - NOMINAL).max(axis=0)[1] > 4
    assert run.clean[-1] == pytest.approx(NOMINAL, abs=0.02)
    assert run.applied[-1, 2] == pytest.approx(300, abs=2)


@VARIANTS
def test_setpoint_is_reached_in_spite_of_model_error(dynamic: bool) -> None:
    reference = STATICS([0.154, 1330.0, 450.0])
    process = Process(CONFIG, Disturbances.none(400), 1, [0.154, 1300.0, 300.0])
    run = simulate(process, kmpc(CONFIG, MODEL, dynamic=dynamic), reference, noisy=False)
    assert run.clean[-1] == pytest.approx(reference, abs=0.01)
    assert np.abs(MODEL.predict(run.applied[-1]) - reference).max() > 0.02


def test_cost_never_grows_when_the_dynamics_are_modelled() -> None:
    reference = STATICS([0.154, 1330.0, 450.0])
    process = Process(CONFIG, Disturbances.none(150), 1, [0.154, 1300.0, 300.0])
    controller = kmpc(CONFIG, MODEL, dynamic=True)
    check = run_check(process, controller, reference, noisy=False)
    cost = np.array([p.cost for p in check.plans])
    assert np.diff(cost).max() < 1e-6 and cost[-1] < 1e-3 * cost[0]


def test_induction_moves_only_in_the_three_input_option() -> None:
    config = CONFIG.with_values(field_move_limit=0.005)
    model, _ = identify(steady_state_data(config, 1)[:TRAINING_SAMPLES])
    controller = kmpc(config, model, dynamic=True)
    process = Process(config, Disturbances.none(60), 1)
    run = simulate(process, controller, [67.5, 78.0], noisy=False)
    assert run.applied[-1, 0] < 0.15
    assert np.abs(np.diff(run.applied[:, 0])).max() <= 0.005 + 1e-9


def test_input_is_held_when_no_solver_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mpc, "solve", lambda *_: None)
    controller = kmpc(CONFIG, MODEL, dynamic=False)
    assert np.array_equal(controller.command(NOMINAL, START, NOMINAL + 1), START)
    assert controller.plan is not None and controller.plan.solver == "hold"


def test_curvature_bounds_the_linearization_error() -> None:
    bound = curvature(MODEL, CONFIG)
    unit = MODEL.input_scaler.scale * MODEL.bandwidth
    rng = np.random.default_rng(1)
    points = np.column_stack(
        [np.full(200, 0.154), rng.uniform(1260, 1510, 200), rng.uniform(250, 550, 200)]
    )
    change = rng.uniform([0, -20, -50], [0, 20, 50], (200, 3))
    linear = MODEL.predict(points) + np.einsum("nma,na->nm", MODEL.jacobian(points), change)
    error = np.abs(MODEL.predict(points + change) - linear)
    s_squared = np.sum((change / unit) ** 2, axis=1)
    assert np.all(error <= s_squared[:, None] * bound / 2 * 1.01)


def test_wrong_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="horizon"):
        Settings(horizon=2, control_horizon=3)
    with pytest.raises(ValueError, match="weights"):
        Settings(soft_weight=0.0)


def test_without_a_reading_the_correction_is_kept() -> None:
    controller = PredictiveController(Linear(), StaticPredictor(), LIMITS)
    controller.command(None, START, NOMINAL)
    assert controller.plan is not None and np.all(controller.plan.correction == 0)
    controller.command(NOMINAL + np.array([0.4, -2.0]), START, NOMINAL)
    controller.command(None, START + np.array([0, 5, 10]), NOMINAL)
    assert controller.plan.correction == pytest.approx([0.4, -2.0])
