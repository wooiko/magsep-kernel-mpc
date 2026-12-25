"""Kernel-based predictive control (K-MPC): MPC with the identified KRR model.

``python -m magsep.kmpc`` prints the figures quoted in CONTROL.md. They check the
controller; they are not the comparison of methods.
"""

import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from magsep.config import Config, load_config
from magsep.identification import TRAINING_SAMPLES, identify, steady_state_data
from magsep.krr import KernelRidge
from magsep.mpc import (
    DynamicPredictor,
    Limits,
    Plan,
    PredictiveController,
    Predictor,
    Settings,
    StaticPredictor,
)
from magsep.process import INPUTS, Disturbances, Process, input_range
from magsep.simulation import Trajectory, simulate
from magsep.statics import Array, StaticMap

VARIANTS = {"static": False, "dynamic": True}


def kmpc(
    config: Config, model: KernelRidge, *, dynamic: bool, settings: Settings | None = None
) -> PredictiveController:
    """K-MPC; ``dynamic`` adds the nominal lag and dead time to the prediction."""
    predictor = make_predictor(config, dynamic=dynamic)
    return PredictiveController(model, predictor, Limits.from_config(config), settings)


def make_predictor(config: Config, *, dynamic: bool) -> Predictor:
    """New predictor of a variant, with the nominal lag and dead time if ``dynamic``."""
    if not dynamic:
        return StaticPredictor()
    return DynamicPredictor(
        config["dead_time"].value, config["time_constant"].value, config["sampling_time"].value
    )


def curvature(model: KernelRidge, config: Config, *, points: int = 21) -> Array:
    """C in the bound s^2 C / 2 on the linearization error, one value per output.

    s is the length of the input change in normalized units divided by the bandwidth. C is
    the largest spectral norm of the Hessian in these units, searched on a grid over the
    ranges of density and flow at the nominal induction.
    """
    low, high = input_range(config)
    density, flow = np.meshgrid(*(np.linspace(low[i], high[i], points) for i in (1, 2)))
    field = np.full(density.size, config["magnetic_field"].value)
    grid = np.column_stack([field, density.ravel(), flow.ravel()])
    unit = model.input_scaler.scale[1:] * model.bandwidth
    columns = []
    for i in (1, 2):
        h = np.zeros(3)
        h[i] = 1e-3 * unit[i - 1]
        slope = (model.jacobian(grid + h) - model.jacobian(grid - h)) / (2 * h[i])
        columns.append(slope[..., 1:] * unit * unit[i - 1])
    hessian = np.stack(columns, axis=-1)
    return np.asarray(np.linalg.norm(hessian, ord=2, axis=(-2, -1)).max(axis=0))


@dataclass(frozen=True, slots=True, eq=False)
class Check:
    """Closed-loop run with everything the controller planned."""

    trajectory: Trajectory
    plans: list[Plan]
    seconds: Array  # wall time of every step, simulation included


def run_check(
    process: Process, controller: PredictiveController, reference: Array, *, noisy: bool
) -> Check:
    plans: list[Plan] = []
    times = [time.perf_counter()]

    def record() -> None:
        assert controller.plan is not None
        plans.append(controller.plan)
        times.append(time.perf_counter())

    trajectory = simulate(process, controller, reference, noisy=noisy, after_step=record)
    return Check(trajectory, plans, np.diff(times))


def _linearization_error(model: KernelRidge, plans: list[Plan], bound: Array) -> tuple[Array, bool]:
    """Largest error along the plans, and whether it is always within s^2 C / 2."""
    worst, within = np.zeros(2), True
    unit = model.input_scaler.scale * model.bandwidth
    for plan in plans:
        change = plan.inputs - plan.path
        linear = model.predict(plan.path) + np.einsum(
            "jma,ja->jm", model.jacobian(plan.path), change
        )
        error = np.abs(model.predict(plan.inputs) - linear)
        s_squared = np.sum((change / unit) ** 2, axis=1)
        within &= bool(np.all(error <= s_squared[:, None] * bound / 2 + 1e-9))
        worst = np.maximum(worst, error.max(axis=0))
    return worst, within


def _check_seed(seed: int) -> dict[str, list[float]]:
    """All figures of one identification data set."""
    config = load_config()
    model, _ = identify(steady_state_data(config, seed)[:TRAINING_SAMPLES])
    limits = Limits.from_config(config)
    point = np.array([config[name].value for name in INPUTS])
    statics = StaticMap.from_config(config)
    nominal, regular = statics(point), statics([point[0], 1330.0, 450.0])
    away = [point[0], 1300.0, 300.0]
    bound = curvature(model, config)
    results: dict[str, list[float]] = {"curvature": list(bound)}

    def run(
        name: str,
        steps: int,
        reference: Array,
        start: list[float] | None = None,
        change: Callable[[Disturbances], Disturbances] = lambda d: d,
        noisy: bool = False,
    ) -> Check:
        controller = kmpc(config, model, dynamic=VARIANTS[name])
        process = Process(config, change(Disturbances.none(steps)), seed, start)
        return run_check(process, controller, reference, noisy=noisy)

    for name in VARIANTS:
        flow = run(name, 240, nominal, change=lambda d: d.with_flow_step(60, 100.0))
        results[f"{name}: error, flow +100"] = list(flow.trajectory.clean[-1] - nominal)

        move = run(name, 400, regular, away)
        results[f"{name}: error, setpoint reached from its side"] = list(
            move.trajectory.clean[-1] - regular
        )
        costs = np.array([plan.cost for plan in move.plans])
        results[f"{name}: largest cost increase"] = [float(np.diff(costs).max())]
        worst, within = _linearization_error(model, move.plans, bound)
        results[f"{name}: linearization error"] = list(worst)
        results[f"{name}: within the bound"] = [float(within)]

        crest = run(name, 400, regular)
        for steps in (100, 400):
            results[f"{name}: error after {steps} steps, setpoint reached from the crest"] = list(
                crest.trajectory.clean[steps - 1] - regular
            )

        noisy = run(name, 240, nominal, noisy=True)
        applied = np.vstack([point, noisy.trajectory.applied])
        excess = np.max(
            [
                np.max(np.abs(np.diff(applied, axis=0)) - limits.move),
                np.max(applied - limits.input_high),
                np.max(limits.input_low - applied),
            ]
        )
        planned = np.array([plan.inputs[0] for plan in noisy.plans])
        results[f"{name}: excess over hard limits"] = [float(excess)]
        results[f"{name}: command changed by the actuator"] = [
            float(np.abs(planned - applied[1:]).max())
        ]
        results[f"{name}: steps without OSQP"] = [
            float(sum(plan.solver != "osqp" for plan in noisy.plans))
        ]
    return results


def _step_time() -> str:
    """Wall time of a step, measured with nothing else running."""
    config = load_config()
    model, _ = identify(steady_state_data(config, 0)[:TRAINING_SAMPLES])
    point = [config[name].value for name in INPUTS]
    nominal = StaticMap.from_config(config)(point)
    cells = []
    for name, dynamic in VARIANTS.items():
        process = Process(config, Disturbances.none(240), 0)
        check = run_check(process, kmpc(config, model, dynamic=dynamic), nominal, noisy=True)
        p50, p95 = 1e3 * np.percentile(check.seconds, [50, 95])
        cells.append(f"{name} {p50:.1f}, {p95:.1f}")
    return f"step time p50, p95, ms: {'; '.join(cells)}"


def report(seeds: int = 30) -> str:
    """Median [minimum, maximum] over independent identification data sets."""
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_check_seed, range(seeds)))
    lines = []
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        cells = [f"{np.median(v):.3g} [{v.min():.3g}, {v.max():.3g}]" for v in values.T]
        lines.append(f"{key}: {'; '.join(cells)}")
    return "\n".join([*lines, _step_time()])


if __name__ == "__main__":
    print(report())
