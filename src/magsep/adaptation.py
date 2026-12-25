"""Adaptation of K-MPC: SVR filter, sliding window, Gaussian process supervisor, R(k).

Every step of ``AdaptiveController``::

    reading -> SVR filter -> window -> refit -> supervisor -> model in use, R(k) -> MPC

Rules, reasons and limits are in ADAPTATION.md; ``python -m magsep.adaptation`` prints the
figures quoted there. They check the mechanisms; they are not the comparison of methods.
"""

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Literal

import numpy as np
from scipy.stats import multivariate_normal
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from magsep.config import Config, load_config
from magsep.identification import (
    TRAINING_SAMPLES,
    Dataset,
    identify,
    rmse,
    steady_state_data,
    true_jacobian,
)
from magsep.kmpc import VARIANTS, kmpc, make_predictor
from magsep.krr import KernelRidge, Scaler
from magsep.mpc import PredictiveController, Predictor, Settings
from magsep.process import INPUTS, Disturbances, Process
from magsep.simulation import Trajectory, simulate
from magsep.statics import Array, StaticMap

# Applied inputs kept to rebuild the state of a predictor. After 60 steps the state before
# them has a weight of exp(-7.5) = 0.06 % at the largest time constant, 480 s.
REPLAY = 60


@dataclass(frozen=True, slots=True)
class AdaptationSettings:
    """Tuning of the adaptation. Thresholds of the variance are in units of the ridge."""

    window: int = 500
    filter_threshold: float = 2.5  # in units of the noise sigma
    jump_length: int = 5  # consecutive anomalies that mean a jump of the process
    refit_period: int = 10  # accepted readings between refits in normal operation
    caution: float = 1.0  # theta_1 / ridge
    fallback: float = 3.0  # theta_2 / ridge
    return_length: int = 5  # consecutive steps below a threshold before the level falls

    def __post_init__(self) -> None:
        if min(self.jump_length, self.refit_period, self.return_length) < 1 or self.window < 2:
            raise ValueError("lengths must be positive and the window at least 2")
        if self.filter_threshold <= 0 or not 0 < self.caution < self.fallback:
            raise ValueError("thresholds must be positive and caution below fallback")


@dataclass(frozen=True, slots=True)
class Parts:
    """Which parts of the adaptation work; the sliding window always does."""

    filter: bool
    supervisor: Literal["none", "relative", "additive"]  # the last two are forms of R(k)


ADAPTATIONS = {
    "window": Parts(filter=False, supervisor="none"),
    "filter": Parts(filter=True, supervisor="none"),
    "full": Parts(filter=True, supervisor="relative"),
    "full-additive": Parts(filter=True, supervisor="additive"),
}


class SvrFilter:
    """Epsilon-insensitive SVR of every output; judges readings by their residual.

    The kernel and the normalization are those of the KRR model. C and epsilon follow
    Cherkassky and Ma (2004) for the given noise sigma.
    """

    def __init__(self, inputs: Array, outputs: Array, model: KernelRidge, noise: Array) -> None:
        self._input_scaler, self._output_scaler = model.input_scaler, model.output_scaler
        z, y = self._input_scaler.normalize(inputs), self._output_scaler.normalize(outputs)
        n = len(z)
        mean, spread = y.mean(axis=0), 3 * y.std(axis=0)
        cost = np.maximum(np.abs(mean + spread), np.abs(mean - spread))
        tube = 3 * noise / self._output_scaler.scale * np.sqrt(np.log(n) / n)
        gamma = 1 / (2 * model.bandwidth**2)
        self._machines = [
            SVR(kernel="rbf", gamma=gamma, C=cost[j], epsilon=tube[j]).fit(z, y[:, j])
            for j in range(y.shape[1])
        ]

    def residual(self, point: Array, reading: Array) -> Array:
        """Reading minus the SVR prediction at one input, in output units."""
        z = self._input_scaler.normalize(point)[None]
        predicted = np.array([machine.predict(z)[0] for machine in self._machines])
        return np.asarray(
            reading - self._output_scaler.mean - self._output_scaler.scale * predicted
        )


class Level(IntEnum):
    """State of the supervisor."""

    NORMAL = 0
    CAUTION = 1  # above theta_1: refit at every accepted reading
    FALLBACK = 2  # above theta_2: also use the initial model where it is known better


class Supervisor:
    """Turns the variance into a level: up at once, down after several steps below."""

    def __init__(self, caution: float, fallback: float, return_length: int) -> None:
        self._thresholds = (caution, fallback)
        self._return_length = return_length
        self._below: list[Level] = []
        self.level = Level.NORMAL

    def update(self, ratio: float) -> Level:
        """``ratio`` is the variance divided by the ridge."""
        now = Level(sum(ratio > threshold for threshold in self._thresholds))
        if now >= self.level:
            self.level = now
            self._below = []
        else:
            self._below.append(now)
            if len(self._below) == self._return_length:
                self.level = max(self._below)
                self._below = []
        return self.level


@dataclass(frozen=True, slots=True)
class Step:
    """What the adaptation did at one step."""

    accepted: bool  # the reading was used for control
    jump: bool  # a jump of the process was confirmed
    refitted: bool
    ratio: float  # variance / ridge of the window model along the path, 0 without supervisor
    level: Level
    initial_model: bool  # the initial model was used instead of that of the window


class AdaptiveController:
    """K-MPC whose model follows the process."""

    def __init__(
        self,
        controller: PredictiveController,
        model: KernelRidge,
        inputs: Array,
        outputs: Array,
        new_predictor: Callable[[], Predictor],
        parts: Parts,
        settings: AdaptationSettings | None = None,
    ) -> None:
        """``model`` is the initial model, fitted to ``inputs`` and ``outputs``."""
        self.controller = controller
        self.parts = parts
        self.settings = s = settings or AdaptationSettings()
        self.steps: list[Step] = []
        self.model = model  # fitted to the window
        self._initial = model
        self._noise = rmse(model.loo_errors)
        self._base_penalty = controller.move_penalty.copy()
        self._new_predictor = new_predictor
        self._inputs = np.array(inputs[-s.window :], dtype=np.float64)
        self._outputs = np.array(outputs[-s.window :], dtype=np.float64)
        self._added = 0  # readings added to the window since the last refit
        self._filter = self._new_filter() if parts.filter else None
        self._streak: list[tuple[Array, Array]] = []
        self._supervisor = Supervisor(s.caution, s.fallback, s.return_length)
        self._applied: deque[Array] = deque(maxlen=REPLAY)
        self._input_lag = new_predictor()

    def command(self, measured: Array, applied: Array, reference: Array) -> Array:
        """Next input from the reading, the input applied before it, and the setpoint."""
        # The reading shows lagged outputs. To first order they belong to the lagged input.
        point = self._input_lag.update(applied)
        accepted, jump = self._take(point, measured)
        refitted = self._refit(jump)

        path = self.controller.next_path(applied)
        ratio, level = 0.0, Level.NORMAL
        supervised = self.parts.supervisor != "none"
        if supervised:
            ratio = _ratio(self.model, path)
            level = self._supervisor.update(ratio)
        # The correction kept for a rejected reading belongs to the model in use, so the
        # model changes only together with an accepted reading.
        if accepted:
            back = level is Level.FALLBACK
            back = back and _ratio(self._initial, path) <= self.settings.fallback
            self._use(self._initial if back else self.model)
        if supervised:
            used = self.controller.model
            assert isinstance(used, KernelRidge)
            self.controller.move_penalty = self._move_penalty(_ratio(used, path))

        command = self.controller.command(measured if accepted else None, applied, reference)
        self._applied.append(np.array(applied))
        initial = self.controller.model is not self.model
        self.steps.append(Step(accepted, jump, refitted, ratio, level, initial))
        return command

    def _take(self, point: Array, measured: Array) -> tuple[bool, bool]:
        """Filter the reading and add it to the window: (accepted, jump confirmed)."""
        if self._filter is not None:
            residual = self._filter.residual(point, measured)
            limit = self.settings.filter_threshold * self._noise
            if self.parts.supervisor != "none":
                # Where the model is uncertain, a residual says less about the sensor.
                limit = limit * np.sqrt(1 + self.model.variance(point) / self.model.ridge)
            if np.any(np.abs(residual) > limit):
                self._streak.append((point, measured))
                if len(self._streak) < self.settings.jump_length:
                    return False, False
                self._jump()
                return True, True
            self._streak = []
        self._add(point[None], measured[None])
        return True, False

    def _jump(self) -> None:
        """Move the old data and models to the new level and accept the streak."""
        assert self._filter is not None
        points, readings = (np.array(part) for part in zip(*self._streak, strict=True))
        self._streak = []
        residuals = [self._filter.residual(p, y) for p, y in zip(points, readings, strict=True)]
        shift = np.median(residuals, axis=0)
        self._outputs = self._outputs + shift
        self.model, self._initial = (_shifted(m, shift) for m in (self.model, self._initial))
        self._add(points, readings)

    def _add(self, points: Array, readings: Array) -> None:
        self._inputs = np.vstack([self._inputs, points])[-self.settings.window :]
        self._outputs = np.vstack([self._outputs, readings])[-self.settings.window :]
        self._added += len(points)

    def _refit(self, now: bool) -> bool:
        period = self.settings.refit_period if self._supervisor.level is Level.NORMAL else 1
        if self._added < period and not now:
            return False
        self._added = 0
        old = self.model
        self.model = KernelRidge.fit(
            self._inputs,
            self._outputs,
            old.bandwidth,
            old.ridge,
            scalers=(old.input_scaler, old.output_scaler),
        )
        if self._filter is not None:
            self._filter = self._new_filter()
        return True

    def _new_filter(self) -> SvrFilter:
        return SvrFilter(self._inputs, self._outputs, self.model, self._noise)

    def _use(self, model: KernelRidge) -> None:
        """Give the controller a model and the predictor state that belongs to it."""
        if model is self.controller.model:
            return
        predictor = self._new_predictor()
        if self._applied:
            for target in model.predict(np.array(self._applied)):
                predictor.update(target)
        self.controller.model, self.controller.predictor = model, predictor

    def _move_penalty(self, ratio: float) -> Array:
        """R(k); an input that is not controlled keeps zero."""
        base, growth = self._base_penalty, ratio / self.settings.fallback
        if self.parts.supervisor == "relative":
            return base * (1 + growth)
        return base + np.where(base > 0, base.max() * growth, 0.0)


def adaptive_kmpc(
    config: Config,
    model: KernelRidge,
    data: Dataset,
    *,
    dynamic: bool,
    parts: Parts,
    settings: Settings | None = None,
    adaptation: AdaptationSettings | None = None,
) -> AdaptiveController:
    """Adaptive K-MPC; ``data`` are the samples to which ``model`` was fitted."""
    return AdaptiveController(
        kmpc(config, model, dynamic=dynamic, settings=settings),
        model,
        data.inputs,
        data.measured,
        lambda: make_predictor(config, dynamic=dynamic),
        parts,
        adaptation,
    )


def _ratio(model: KernelRidge, path: Array) -> float:
    """Largest variance along the path, each output in units of its own ridge."""
    return float(np.max(model.variance(path) / model.ridge))


def _shifted(model: KernelRidge, shift: Array) -> KernelRidge:
    scaler = model.output_scaler
    return replace(model, output_scaler=Scaler(scaler.mean + shift, scaler.scale))


# --- Checks quoted in ADAPTATION.md


@dataclass(frozen=True, slots=True, eq=False)
class Check:
    """Closed-loop run with everything the adaptation did."""

    trajectory: Trajectory
    controller: AdaptiveController
    seconds: Array  # wall time of every step, simulation included

    def column(self, name: str) -> Array:
        return np.array([getattr(step, name) for step in self.controller.steps], dtype=np.float64)


def run_check(
    process: Process, controller: AdaptiveController, reference: Array, *, noisy: bool = True
) -> Check:
    times = [time.perf_counter()]
    trajectory = simulate(
        process,
        controller,
        reference,
        noisy=noisy,
        after_step=lambda: times.append(time.perf_counter()),
    )
    return Check(trajectory, controller, np.diff(times))


def domain_grid(low: Array, high: Array, field: float, points: int = 15) -> Array:
    """Inputs (B, rho, Q) on a grid over ranges of density and flow."""
    density, flow = np.meshgrid(*(np.linspace(low[i], high[i], points) for i in (0, 1)))
    return np.column_stack([np.full(density.size, field), density.ravel(), flow.ravel()])


def samples_inside(
    config: Config, seed: int | np.random.SeedSequence, low: Array, high: Array, samples: int
) -> Dataset:
    """Steady-state samples whose density and flow are within the given limits."""
    data = steady_state_data(config, seed, samples=20 * samples)
    inside = np.all((data.inputs[:, 1:] >= low) & (data.inputs[:, 1:] <= high), axis=1)
    rows = np.flatnonzero(inside)[:samples]
    if len(rows) < samples:
        raise ValueError("the limits leave too few samples")
    return Dataset(data.inputs[rows], data.measured[rows], data.clean[rows])


def _check_seed(seed: int) -> dict[str, list[float]]:
    """All figures of one identification data set."""
    config = load_config()
    data = steady_state_data(config, seed)[:TRAINING_SAMPLES]
    model, _ = identify(data)
    point = np.array([config[name].value for name in INPUTS])
    statics = StaticMap.from_config(config)
    nominal = statics(point)
    grid = domain_grid(np.array([1240.0, 200.0]), np.array([1530.0, 600.0]), point[0])
    truth = true_jacobian(config, point)[:, 1:]
    results: dict[str, list[float]] = {
        "variance / ridge over the training range, largest": [_ratio(model, grid)],
        "initial model: error of d recovery/d Q, %": [
            100 * (model.jacobian(point)[1, 2] / truth[1, 1] - 1)
        ],
    }

    def run(name: str, parts: str, disturbances: Disturbances, jump_length: int = 5) -> Check:
        controller = adaptive_kmpc(
            config,
            model,
            data,
            dynamic=VARIANTS[name],
            parts=ADAPTATIONS[parts],
            adaptation=AdaptationSettings(jump_length=jump_length),
        )
        return run_check(Process(config, disturbances, seed), controller, nominal)

    for name in VARIANTS:
        quiet = run(name, "full", Disturbances.none(240))
        results[f"{name}: no faults, rejected or in a jump, %"] = [
            100 * float(1 - np.mean(quiet.column("accepted")))
        ]
        results[f"{name}: no faults, jumps"] = [float(quiet.column("jump").sum())]

        rng = np.random.default_rng([seed, 1])
        faults = Disturbances.none(240).with_sensor_faults(config, rng, outliers=50)
        check = run(name, "full", faults)
        # Step k of the controller judges the reading returned by step k - 1 of the process.
        rejected = check.column("accepted")[1:] == 0
        outlier = faults.outlier[:-1] > 0
        hits = float(np.sum(rejected & outlier))
        results[f"{name}: 50 outliers, precision and recall, %"] = [
            100 * hits / max(float(rejected.sum()), 1),
            100 * hits / float(outlier.sum()),
        ]
        results[f"{name}: 50 outliers, jumps"] = [float(check.column("jump").sum())]

        for size, length in ((-6.0, 5), (-4.0, 5), (-6.0, 3), (-4.0, 3)):
            drift = np.zeros((120, 2))
            drift[40:, 0] = size
            step = run(name, "full", replace(Disturbances.none(120), drift=drift), length)
            jumps = np.flatnonzero(step.column("jump")) - 40
            late = jumps[jumps >= 0]
            key = f"{name}: grade {size:+.0f} % Fe at once, jump length {length}"
            results[f"{key}, confirmed"] = [float(late.size > 0)]
            results[f"{key}, steps to confirm (80: never)"] = [
                float(late[0]) if late.size else 80.0
            ]

        for parts in ("window", "filter", "full"):
            long = run(name, parts, Disturbances.none(480))
            fitted = long.controller.model
            results[f"{name}, {parts}: 480 steps, error of d recovery/d Q, %"] = [
                100 * (fitted.jacobian(point)[1, 2] / truth[1, 1] - 1)
            ]
            results[f"{name}, {parts}: 480 steps, error at the operating point"] = list(
                np.abs(fitted.predict(point) - nominal)
            )
            ratios = np.max(fitted.variance(grid) / fitted.ridge, axis=1)
            results[f"{name}, {parts}: 480 steps, % of the range above theta_1, theta_2"] = [
                100 * float(np.mean(ratios > limit)) for limit in (1.0, 3.0)
            ]

        results |= {f"{name}: {k}": v for k, v in _unknown_region(config, seed, name).items()}
    return results


def _unknown_region(config: Config, seed: int, name: str) -> dict[str, list[float]]:
    """Trained on a part of the range; the setpoint leaves it at step 20, returns at 100."""
    low, high = np.array([1240.0, 200.0]), np.array([1385.0, 400.0])
    data = samples_inside(config, seed, low, high, TRAINING_SAMPLES)
    model, _ = identify(data)
    field = config["magnetic_field"].value
    inside, outside = [field, 1310.0, 300.0], [field, 1340.0, 550.0]
    statics = StaticMap.from_config(config)
    steps = np.arange(180)[:, None]
    reference = np.where((steps >= 20) & (steps < 100), statics(outside), statics(inside))
    process = Process(config, Disturbances.none(180), seed, inside)
    controller = adaptive_kmpc(
        config, model, data, dynamic=VARIANTS[name], parts=ADAPTATIONS["full"]
    )
    check = run_check(process, controller, reference)
    level, ratio = check.column("level"), check.column("ratio")
    return {
        "unknown region, variance / ridge of the initial model at the setpoint": [
            _ratio(model, np.array([outside]))
        ],
        "unknown region, variance / ridge before, largest outside, last": [
            float(ratio[:20].max()),
            float(ratio[20:100].max()),
            float(ratio[-1]),
        ],
        "unknown region, steps in caution and fallback": [
            float(np.sum(level == Level.CAUTION)),
            float(np.sum(level == Level.FALLBACK)),
        ],
        "unknown region, level at the end": [float(level[-1])],
    }


def _step_time() -> str:
    """Wall time of a step, measured with nothing else running."""
    config = load_config()
    data = steady_state_data(config, 0)[:TRAINING_SAMPLES]
    model, _ = identify(data)
    nominal = StaticMap.from_config(config)([config[name].value for name in INPUTS])
    cells = []
    for name, dynamic in VARIANTS.items():
        controller = adaptive_kmpc(config, model, data, dynamic=dynamic, parts=ADAPTATIONS["full"])
        check = run_check(Process(config, Disturbances.none(240), 0), controller, nominal)
        p50, p95 = 1e3 * np.percentile(check.seconds, [50, 95])
        cells.append(f"{name} {p50:.1f}, {p95:.1f}, largest {1e3 * check.seconds.max():.1f}")
    return f"step time p50, p95, ms: {'; '.join(cells)}"


def anomaly_probability(config: Config, scale: float = 0.0) -> float:
    """Chance that a reading is an anomaly if the SVR equals the true output.

    ``scale`` is that of an outlier, 0 for plain noise.
    """
    limit = AdaptationSettings().filter_threshold / np.sqrt(1 + scale**2)
    correlation = config["noise_correlation"].value
    normal = multivariate_normal(cov=[[1, correlation], [correlation, 1]])
    return float(1 - normal.cdf([limit, limit], lower_limit=[-limit, -limit]))


def _filter_theory() -> list[str]:
    """What the filter can do at best, from the distributions of noise and outliers."""
    config = load_config()
    false = anomaly_probability(config)
    recall = anomaly_probability(config, config["outlier_scale"].value)
    lines = [f"theory: rejected without faults {100 * false:.1f} %, recall {100 * recall:.1f} %"]
    for share in (0.05, 50 / 240):
        p = share * recall + (1 - share) * false
        runs = [f"{length}: {240 * (1 - p) * p**length:.4f}" for length in (3, 4, 5)]
        lines.append(
            f"theory, {100 * share:.0f} % outliers: precision {100 * share * recall / p:.0f} %, "
            f"false jumps in 240 steps by jump length {', '.join(runs)}"
        )
    return lines


def report(seeds: int = 30) -> str:
    """Median [minimum, maximum] over independent identification data sets."""
    # One BLAS thread per process: the processes already use every core.
    with ProcessPoolExecutor(initializer=threadpool_limits, initargs=(1,)) as pool:
        rows = list(pool.map(_check_seed, range(seeds)))
    lines = _filter_theory()
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        cells = [
            f"{np.median(v):.3g} [{v.min():.3g}, {v.max():.3g}], mean {v.mean():.3g}"
            for v in values.T
        ]
        lines.append(f"{key}: {'; '.join(cells)}")
    return "\n".join([*lines, _step_time()])


if __name__ == "__main__":
    print(report())
