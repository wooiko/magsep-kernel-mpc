"""Checks of the baseline methods quoted in BASELINES.md.

``python -m magsep.baselines`` prints them. They show that every method works as intended with
its starting values. They are not the comparison of methods.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from threadpoolctl import threadpool_limits

from magsep.config import Config, load_config
from magsep.identification import TRAINING_SAMPLES, identify, rmse, steady_state_data
from magsep.methods import BASELINES, Builder, Method
from magsep.models import Affine, GreyBox, identify_neural
from magsep.mpc import Limits, StaticModel
from magsep.pid import LoopModel
from magsep.process import INPUTS, Disturbances, Process
from magsep.simulation import Trajectory, simulate
from magsep.statics import Array, StaticMap


def _run(
    config: Config,
    method: Method,
    build: Builder,
    seed: int,
    disturbances: Disturbances,
    reference: Array,
    start: list[float] | None = None,
    noisy: bool = False,
) -> Trajectory:
    process = Process(config, disturbances, seed, start)
    return simulate(process, build(method.defaults()), reference, noisy=noisy)


def _check_seed(seed: int) -> dict[str, list[float]]:
    """All figures of one identification data set."""
    config = load_config()
    data = steady_state_data(config, seed)
    training, test = data[:TRAINING_SAMPLES], data[TRAINING_SAMPLES:]
    limits = Limits.from_config(config)
    point = np.array([config[name].value for name in INPUTS])
    statics = StaticMap.from_config(config)
    nominal, regular = statics(point), statics([point[0], 1330.0, 450.0])

    neural, units, decay = identify_neural(training)
    models: dict[str, StaticModel] = {
        "affine": Affine.fit(training),
        "grey-box": GreyBox.fit(training),
        "neural": neural,
        "kernel": identify(training)[0],
    }
    results: dict[str, list[float]] = {
        f"{name} model: error to the true output": list(
            rmse(model.predict(test.inputs) - test.clean)
        )
        for name, model in models.items()
    }
    results["neural model: units, decay"] = [float(units), decay]
    loops = LoopModel.fit(training)
    results["loop model: density of the highest grade"] = [
        loops.best_density(float(limits.input_low[1]), float(limits.input_high[1]))
    ]

    for name, method in BASELINES.items():
        build = method.prepare(config, training)
        run = partial(_run, config, method, build, seed)
        quiet = Disturbances.none(400)
        flow = run(quiet.with_flow_step(20, 100.0), nominal)
        results[f"{name}: error, flow +100"] = list(np.abs(flow.clean[-1] - nominal))
        move = run(quiet, regular, [point[0], 1300.0, 300.0])
        results[f"{name}: error, setpoint reached from its side"] = list(
            np.abs(move.clean[-1] - regular)
        )
        crest = run(quiet, regular)
        results[f"{name}: grade error, setpoint reached from the crest, 100 and 400 steps"] = [
            float(crest.clean[steps - 1, 0] - regular[0]) for steps in (100, 400)
        ]
        noisy = run(Disturbances.none(240), nominal, noisy=True)
        applied = np.vstack([point, noisy.applied])
        excess = max(
            float(np.max(np.abs(np.diff(applied, axis=0)) - limits.move)),
            float(np.max(applied - limits.input_high)),
            float(np.max(limits.input_low - applied)),
        )
        results[f"{name}: excess over hard limits, with noise"] = [excess]
    return results


def _limited(seed: int) -> dict[str, list[float]]:
    with threadpool_limits(1):
        return _check_seed(seed)


def _record(times: list[float]) -> None:
    times.append(time.perf_counter())


def _step_time() -> list[str]:
    """Wall time of a step, measured with nothing else running."""
    config = load_config()
    data = steady_state_data(config, 0)[:TRAINING_SAMPLES]
    nominal = StaticMap.from_config(config)([config[name].value for name in INPUTS])
    lines = []
    for name, method in BASELINES.items():
        controller = method.prepare(config, data)(method.defaults())
        times = [time.perf_counter()]
        simulate(
            Process(config, Disturbances.none(240), 0),
            controller,
            nominal,
            after_step=partial(_record, times),
        )
        p50, p95 = 1e3 * np.percentile(np.diff(times), [50, 95])
        lines.append(f"{name}: step time p50, p95, ms: {p50:.2f}, {p95:.2f}")
    return lines


def report(seeds: int = 30) -> str:
    """Median [minimum, maximum] over independent identification data sets."""
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_limited, range(seeds)))
    lines = []
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        cells = [f"{np.median(v):.3g} [{v.min():.3g}, {v.max():.3g}]" for v in values.T]
        lines.append(f"{key}: {'; '.join(cells)}")
    return "\n".join([*lines, *_step_time()])


if __name__ == "__main__":
    print(report())
