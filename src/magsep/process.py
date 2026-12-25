"""Simulated separation process: statics, dynamics, measurement and disturbances.

Signal path, documented in MODEL.md::

    command -> actuator limits -> + flow disturbance -> static map of the current ore
            -> + drift -> first-order lag -> dead time -> + noise and faults -> measurement

Inputs are ordered (B, rho, Q), outputs (grade, recovery).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from magsep.config import Config, load_config
from magsep.statics import ORES, Array, StaticMap
from magsep.validation import MAGNETITE_FE, solids_density, solids_rate

INPUTS = ("magnetic_field", "pulp_density", "feed_flow")
MOVE_LIMITS = ("field_move_limit", "density_move_limit", "flow_move_limit")


@dataclass(frozen=True, slots=True, eq=False)
class Disturbances:
    """Everything that acts on the process besides the controller, one row per step.

    Process disturbances (``flow``, ``drift``, ``ore``) in row k act during step k.
    Sensor faults (``outlier``, ``stuck``) in row k act on the measurement that step k returns.
    """

    flow: Array  # added to the feed flow after the actuator, m^3/h, shape (n,)
    drift: Array  # added to the steady-state outputs, % Fe and %, shape (n, 2)
    ore: tuple[str, ...]  # ore type, length n
    outlier: Array  # outlier scale in units of the noise sigma, 0 for none, shape (n,)
    stuck: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]  # reading is frozen, shape (n,)

    def __post_init__(self) -> None:
        n = len(self.ore)
        shapes = (self.flow.shape, self.drift.shape, self.outlier.shape, self.stuck.shape)
        if shapes != ((n,), (n, 2), (n,), (n,)):
            raise ValueError(f"inconsistent disturbance shapes for {n} steps: {shapes}")
        if not set(self.ore) <= set(ORES):
            raise ValueError(f"unknown ore in {sorted(set(self.ore))}, expected {ORES}")
        if np.any(self.outlier < 0):
            raise ValueError("outlier scale must not be negative")

    def __len__(self) -> int:
        return len(self.ore)

    @classmethod
    def none(cls, steps: int, ore: str = "MX") -> Self:
        """No disturbance; build others from it with the ``with_*`` methods."""
        return cls(
            flow=np.zeros(steps),
            drift=np.zeros((steps, 2)),
            ore=(ore,) * steps,
            outlier=np.zeros(steps),
            stuck=np.zeros(steps, dtype=np.bool_),
        )

    def with_flow_step(self, start: int, size: float) -> Self:
        """Add a step of the feed flow, m^3/h, from step ``start`` on."""
        flow = self.flow.copy()
        flow[start:] += size
        return replace(self, flow=flow)

    def with_linear_drift(self, grade: float, recovery: float) -> Self:
        """Add a ramp from zero that reaches the given offsets at the last step."""
        ramp = np.linspace(0.0, 1.0, len(self))[:, None]
        return replace(self, drift=self.drift + ramp * np.array([grade, recovery]))

    def with_ore(self, start: int, ore: str) -> Self:
        """Switch to another ore type from step ``start`` on."""
        return replace(self, ore=self.ore[:start] + (ore,) * len(self.ore[start:]))

    def with_sensor_faults(
        self,
        config: Config,
        rng: np.random.Generator,
        *,
        outliers: int = 0,
        stuck_episodes: int = 0,
    ) -> Self:
        """Replace the sensor faults with randomly placed ones.

        The numbers of faults are exact. Episodes neither overlap nor touch, and an
        outlier never falls inside an episode, where it could not be seen.
        """
        n, length = len(self), round(config["stuck_sensor_steps"].value)
        slots = n - stuck_episodes * length + 1
        if min(outliers, stuck_episodes) < 0 or slots < stuck_episodes or slots - 1 < outliers:
            raise ValueError(f"{outliers} outliers and {stuck_episodes} episodes do not fit {n}")
        stuck = np.zeros(n, dtype=np.bool_)
        starts = np.sort(rng.choice(slots, stuck_episodes, replace=False))
        for i, start in enumerate(starts):
            stuck[start + i * length : start + (i + 1) * length] = True
        outlier = np.zeros(n)
        outlier[rng.choice(np.flatnonzero(~stuck), outliers, replace=False)] = config[
            "outlier_scale"
        ].value
        return replace(self, outlier=outlier, stuck=stuck)


@dataclass(frozen=True, slots=True, eq=False)
class Sample:
    """State at the end of a step. Controllers may use only ``applied`` and ``measured``."""

    applied: Array  # input after the actuator limits
    actual: Array  # input that reached the process, with the flow disturbance
    output: Array  # process output now, before the dead time
    clean: Array  # what the analyser would show without noise and faults
    measured: Array
    drum_load: float  # dry solids per drum, t/h
    overloaded: bool  # drum_load is above the rated capacity


class SolidsLoad:
    """Dry solids load of one drum as a function of density and flow."""

    def __init__(self, config: Config) -> None:
        self._solid = solids_density(config["feed_grade"].value)
        self._drums = config["drums_in_parallel"].value
        self.capacity = config["drum_solids_capacity"].value  # t/h per drum

    def per_drum(self, density: float, flow: float) -> float:
        """Dry solids per drum, t/h."""
        return solids_rate(flow, density, self._solid) / self._drums

    def max_flow(self, density: float) -> float:
        """Total flow, m^3/h, that loads every drum to its rated capacity."""
        return self.capacity / self.per_drum(density, 1.0)


class Process:
    """Closed-loop simulation object with a fixed number of steps.

    It starts in the steady state of ``initial_input`` for the first ore. All random
    numbers are drawn at construction, so two controllers run with the same seed and
    disturbances see exactly the same noise and faults.
    """

    def __init__(
        self,
        config: Config,
        disturbances: Disturbances,
        seed: int | np.random.SeedSequence,
        initial_input: ArrayLike | None = None,
    ) -> None:
        self._disturbances = disturbances
        self._maps = {ore: StaticMap.from_config(config, ore) for ore in ORES}
        self.load = SolidsLoad(config)
        self.low, self.high = input_range(config)
        self.move_limit = np.array([config[name].value for name in MOVE_LIMITS])
        self._output_low, self._output_high = output_limits(config)

        period = config["sampling_time"].value
        delay, lag = config["dead_time"].value, config["time_constant"].value
        # The dead time is whole + part steps. A reading at the end of step k shows the
        # output (1 - part) into step k - whole, so that point is stored for every step.
        self._whole_delay = math.floor(delay / period)
        part = delay / period - self._whole_delay
        self._decay = math.exp(-period / lag)
        self._decay_to_reading = math.exp(-(1 - part) * period / lag)

        steps = len(disturbances)
        noise_rng, outlier_rng = np.random.default_rng(seed).spawn(2)
        factor = noise_factor(config)
        self._noise = noise_rng.standard_normal((steps + 1, 2)) @ factor.T
        self._outliers = (
            outlier_rng.standard_normal((steps, 2)) @ factor.T * disturbances.outlier[:, None]
        )

        if initial_input is None:
            initial_input = [config[name].value for name in INPUTS]
        self._applied = np.array(initial_input, dtype=np.float64)
        if self._applied.shape != (3,) or not np.all(
            (self.low <= self._applied) & (self._applied <= self.high)
        ):
            raise ValueError(f"initial input {self._applied} is outside the input range")
        first_ore = disturbances.ore[0] if steps else "MX"
        self._output = self._limit(self._maps[first_ore](self._applied))
        self._readings = [self._output] * (self._whole_delay + 1)
        self._measured = self._output + self._noise[0]
        self.step_index = 0
        self.initial = self._sample(self._applied, self._output)

    def __len__(self) -> int:
        return len(self._disturbances)

    def step(self, command: ArrayLike) -> Sample:
        """Hold ``command`` for one sampling period and return the state at its end."""
        k, d = self.step_index, self._disturbances
        if k >= len(d):
            raise IndexError(f"the simulation has only {len(d)} steps")
        u = np.asarray(command, dtype=np.float64)
        if u.shape != (3,) or not np.all(np.isfinite(u)):
            raise ValueError(f"command must be three finite numbers, got {command!r}")
        self._applied = np.clip(
            np.clip(u, self._applied - self.move_limit, self._applied + self.move_limit),
            self.low,
            self.high,
        )
        actual = self._applied + np.array([0.0, 0.0, d.flow[k]])
        if actual[2] <= 0:
            raise ValueError(f"the flow disturbance leaves no feed at step {k}")

        target = self._limit(self._maps[d.ore[k]](actual) + d.drift[k])
        reading = target + (self._output - target) * self._decay_to_reading
        self._output = target + (self._output - target) * self._decay
        self._readings = [*self._readings[1:], reading]
        clean = self._readings[0]
        if not d.stuck[k]:
            self._measured = clean + self._noise[k + 1] + self._outliers[k]
        self.step_index += 1
        return self._sample(actual, clean)

    def _limit(self, output: Array) -> Array:
        return np.clip(output, self._output_low, self._output_high)

    def _sample(self, actual: Array, clean: Array) -> Sample:
        load = self.load.per_drum(float(actual[1]), float(actual[2]))
        return Sample(
            applied=self._applied.copy(),
            actual=actual.copy(),
            output=self._output.copy(),
            clean=clean.copy(),
            measured=self._measured.copy(),
            drum_load=load,
            overloaded=load > self.load.capacity,
        )


def input_range(config: Config) -> tuple[Array, Array]:
    """Lower and upper limits of (B, rho, Q)."""
    limits = []
    for name in INPUTS:
        low, high = config[name].low, config[name].high
        if low is None or high is None:
            raise ValueError(f"{name} needs a range")
        limits.append((low, high))
    low_limits, high_limits = np.array(limits, dtype=np.float64).T
    return low_limits, high_limits


def output_limits(config: Config) -> tuple[Array, Array]:
    """Physical limits: grade from the feed to pure magnetite, recovery 0-100 %."""
    return np.array([config["feed_grade"].value, 0.0]), np.array([MAGNETITE_FE, 100.0])


def noise_factor(config: Config) -> Array:
    """Lower triangular L with L L^T equal to the covariance of the measurement noise."""
    grade, recovery = config["grade_noise_std"].value, config["recovery_noise_std"].value
    correlation = config["noise_correlation"].value
    return np.array(
        [[grade, 0.0], [recovery * correlation, recovery * math.sqrt(1 - correlation**2)]]
    )


def reachable_grade(config: Config, ore: str = "MX", *, points: int = 201) -> tuple[float, float]:
    """Lowest and highest steady-state grade at the fixed induction within the rated load.

    Searched on a grid over the density and flow ranges that includes the optimal density.
    """
    low, high = input_range(config)
    statics = StaticMap.from_config(config, ore)
    optimum = np.clip(statics.optimal_density, low[1], high[1])
    density, flow = np.meshgrid(
        np.append(np.linspace(low[1], high[1], points), optimum),
        np.linspace(low[2], high[2], points),
    )
    rated = flow <= np.vectorize(SolidsLoad(config).max_flow)(density)
    grade = statics.grade(config["magnetic_field"].value, density, flow)[rated]
    return float(grade.min()), float(grade.max())


def report(ores: Sequence[str] = ORES) -> str:
    """Figures quoted in MODEL.md."""
    config = load_config()
    load = SolidsLoad(config)
    b, density, flow = (config[name].value for name in INPUTS)
    lines = []
    for ore in ores:
        statics = StaticMap.from_config(config, ore)
        grade, recovery = statics([b, density, flow])
        disturbed = statics([b, density, flow + 100]) - [grade, recovery]
        low, high = reachable_grade(config, ore)
        lines.append(
            f"ore {ore}: grade {grade:.2f} % Fe, recovery {recovery:.1f} % at the operating point; "
            f"Q + 100 m^3/h changes them by {disturbed[0]:+.2f} and {disturbed[1]:+.1f}; "
            f"reachable grade {low:.1f}-{high:.1f} % Fe"
        )
    for rho in (1240.0, 1400.0, 1530.0):
        lines.append(f"rated load at rho={rho:.0f}: Q = {load.max_flow(rho):.0f} m^3/h")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
