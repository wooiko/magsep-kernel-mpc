"""Protocol of the comparison: seeds, budget, scenarios, metrics, variants, decision rule.

Everything here was fixed before the first run of the comparison. Reasons are in PROTOCOL.md;
``python -m magsep.protocol`` prints the figures quoted there. Nothing in this module runs a
controller.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import binom

from magsep.adaptation import samples_inside
from magsep.config import Config, load_config
from magsep.identification import TRAINING_SAMPLES, Dataset, steady_state_data
from magsep.process import (
    INPUTS,
    Disturbances,
    Process,
    SolidsLoad,
    input_range,
    reachable_grade,
)
from magsep.simulation import Trajectory
from magsep.statics import Array, StaticMap, recalibrate

# --- Seeds and budget. Seeds 0-29 and 100-102 were used in the checks of tasks before.

TUNING_SEEDS = tuple(range(1000, 1006))
SEARCH_SEED = 2000
EVALUATION_SEEDS = tuple(range(3000, 3030))
TIMING_SEEDS = tuple(range(4000, 4003))
TUNING_BUDGET = 60  # evaluations for every method; one is all tuning runs of all tuning seeds

# --- Methods

MAIN_METHOD = "kmpc-dynamic-full"
BASELINE_METHODS = ("pid", "adaptive-pid", "lmpc", "nmpc", "neural-mpc")

# --- Score and decision

RECOVERY_WEIGHT = 12 / 40  # % Fe per % of recovery, ratio of the output scales in Q
RELEVANT_DIFFERENCE = 0.1  # % Fe
CONFIDENCE = 0.95  # of one interval
FAMILY_CONFIDENCE = 1 - (1 - CONFIDENCE) / len(BASELINE_METHODS)  # decisions, Bonferroni

BANDWIDTH_FACTORS = (0.7, 0.85, 1.0, 1.15, 1.3)  # S7
S2_RECOVERY_MARGIN = 1.0  # % below the highest recovery at which both grades are reachable
STUCK_EPISODES = 5


class Stream(IntEnum):
    """Independent random streams of one seed."""

    DATA = 0
    PROCESS = 1
    FAULTS = 2


def stream(seed: int, kind: Stream, run: str = "") -> np.random.SeedSequence:
    """Random stream of a seed, for one named run or for all of them.

    A new object at every call: spawning changes the state of a ``SeedSequence``.
    """
    return np.random.SeedSequence([seed, int(kind), *run.encode()])


# --- Scenarios


@dataclass(frozen=True, slots=True, eq=False)
class Setup:
    """One closed-loop run except the controller."""

    config: Config
    disturbances: Disturbances
    reference: Array  # one row per step
    initial_input: Array
    noise: np.random.SeedSequence

    def process(self) -> Process:
        """New process; every call gives the same noise and faults."""
        entropy = np.random.SeedSequence(self.noise.entropy)
        return Process(self.config, self.disturbances, entropy, self.initial_input)


@dataclass(frozen=True, slots=True)
class Scenario:
    """``build`` gives disturbances, setpoints and the initial input."""

    build: Callable[[Config, np.random.Generator], tuple[Disturbances, Array, Array]]
    first: int = 0  # first step that counts in the metrics
    data: Callable[[Config, np.random.SeedSequence], Dataset] | None = None  # None: nominal

    def setup(self, name: str, config: Config, seed: int) -> Setup:
        rng = np.random.default_rng(stream(seed, Stream.FAULTS, name))
        disturbances, reference, start = self.build(config, rng)
        rows = np.broadcast_to(reference, (len(disturbances), 2)).copy()
        return Setup(config, disturbances, rows, start, stream(seed, Stream.PROCESS, name))

    def training(self, config: Config, seed: int) -> Dataset:
        """Identification data; the same for every scenario that names no other data."""
        entropy = stream(seed, Stream.DATA)
        if self.data is not None:
            return self.data(config, entropy)
        return steady_state_data(config, entropy, samples=TRAINING_SAMPLES)


def operating_point(config: Config) -> Array:
    return np.array([config[name].value for name in INPUTS])


def _nominal(config: Config) -> tuple[Array, Array]:
    """Setpoint and initial input: the operating point with the nominal ore."""
    point = operating_point(config)
    return StaticMap.from_config(config)(point), point


def _switched(before: Array, during: Array, steps: int, on: int, off: int) -> Array:
    k = np.arange(steps)[:, None]
    return np.where((k >= on) & (k < off), during, before)


def common_recovery(config: Config, grades: ArrayLike) -> float:
    """Highest steady-state recovery at which every one of ``grades`` is reachable.

    Nominal ore, within the input ranges and the rated load, and on the side of low density,
    where the PID loop works. Searched on a grid. Raises ValueError if there is none.
    """
    statics, load = StaticMap.from_config(config), SolidsLoad(config)
    low, high = input_range(config)
    field = config["magnetic_field"].value
    density = np.linspace(low[1], min(high[1], statics.optimal_density), 581)
    rated = np.minimum(high[2], [load.max_flow(rho) for rho in density])
    base = statics.recovery_max * (1 + statics.density_slope * (density - statics.nominal_density))
    base = base * -math.expm1(-statics.field_rate * field)
    wanted = np.asarray(grades, dtype=np.float64)
    for recovery in np.arange(100.0, 50.0, -0.05):
        possible = recovery < base
        flow = np.full_like(density, np.inf)
        flow[possible] = -statics.flow_scale / np.log1p(-recovery / base[possible])
        inside = (low[2] <= flow) & (flow <= rated)
        if not inside.any():
            continue
        grade = statics.grade(field, density[inside], flow[inside])
        if grade.min() <= wanted.min() and wanted.max() <= grade.max():
            return float(recovery)
    raise ValueError(f"no recovery allows all grades {wanted.tolist()}")


def _s1(config: Config, _: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    return Disturbances.none(240), *_nominal(config)


def _s2(config: Config, _: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    recovery = common_recovery(config, S2_GRADES) - S2_RECOVERY_MARGIN
    low, high = (np.array([grade, recovery]) for grade in S2_GRADES)
    return Disturbances.none(240), _switched(low, high, 240, *S2_STEPS), operating_point(config)


def _s3(config: Config, _: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    return Disturbances.none(180).with_flow_step(60, 100.0), *_nominal(config)


def _s4(
    grade_sign: int, recovery_sign: int
) -> Callable[[Config, np.random.Generator], tuple[Disturbances, Array, Array]]:
    def build(config: Config, _: np.random.Generator) -> tuple[Disturbances, Array, Array]:
        drift = Disturbances.none(480).with_linear_drift(
            grade_sign * config["grade_drift"].value, recovery_sign * config["recovery_drift"].value
        )
        return drift, *_nominal(config)

    return build


def _s5_outliers(config: Config, rng: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    faults = Disturbances.none(240).with_sensor_faults(config, rng, outliers=50)
    return faults, *_nominal(config)


def _s5_rare(config: Config, rng: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    outliers = round(240 * config["outlier_fraction"].value)
    faults = Disturbances.none(240).with_sensor_faults(config, rng, outliers=outliers)
    return faults, *_nominal(config)


def _s5_stuck(config: Config, rng: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    faults = Disturbances.none(240).with_sensor_faults(config, rng, stuck_episodes=STUCK_EPISODES)
    return faults, *_nominal(config)


def _s6(config: Config, _: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    statics, field = StaticMap.from_config(config), config["magnetic_field"].value
    inside, outside = np.array([field, 1340.0, 380.0]), np.array([field, 1340.0, 550.0])
    reference = _switched(statics(inside), statics(outside), 120, 30, 80)
    return Disturbances.none(120), reference, inside


def _s6_data(config: Config, seed: np.random.SeedSequence) -> Dataset:
    low, high = np.array([1240.0, 200.0]), np.array([1385.0, 400.0])
    return samples_inside(config, seed, low, high, TRAINING_SAMPLES)


def _ore(config: Config, _: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    return Disturbances.none(240, "M").with_ore(80, "Q"), *_nominal(config)


def _ore_data(config: Config, seed: np.random.SeedSequence) -> Dataset:
    return steady_state_data(config, seed, "M", samples=TRAINING_SAMPLES)


S2_GRADES = (65.0, 66.5)
S2_STEPS = (80, 160)

SCENARIOS: Mapping[str, Scenario] = {
    "S1": Scenario(_s1),
    "S2": Scenario(_s2),
    "S3": Scenario(_s3, first=60),
    "S4-down": Scenario(_s4(-1, -1)),
    "S4-up": Scenario(_s4(1, 1)),
    "S5-outliers": Scenario(_s5_outliers),
    "S5-rare": Scenario(_s5_rare),
    "S5-stuck": Scenario(_s5_stuck),
    "S6": Scenario(_s6, first=30, data=_s6_data),
    "ORE": Scenario(_ore, first=80, data=_ore_data),
}
# Only for the sensitivity analysis: grade and recovery drift in opposite directions.
OPPOSITE_DRIFT: Mapping[str, Scenario] = {
    "S4-grade-down": Scenario(_s4(-1, 1)),
    "S4-grade-up": Scenario(_s4(1, -1)),
}


# --- Tuning runs


def _tuning_setpoint(config: Config, _: np.random.Generator) -> tuple[Disturbances, Array, Array]:
    """Setpoint of another steady state and back."""
    nominal, point = _nominal(config)
    other = StaticMap.from_config(config)(point + np.array([0.0, -60.0, 50.0]))
    return Disturbances.none(240), _switched(nominal, other, 240, 40, 140), point


def _tuning_disturbance(
    config: Config, rng: np.random.Generator
) -> tuple[Disturbances, Array, Array]:
    """Flow step, slow drift and rare outliers, all smaller than in the scenarios."""
    sign = rng.choice([-1.0, 1.0])
    disturbances = (
        Disturbances.none(240)
        .with_flow_step(60, -60.0)
        .with_linear_drift(sign * 1.5, sign * 2.5)
        .with_sensor_faults(config, rng, outliers=round(240 * config["outlier_fraction"].value))
    )
    return disturbances, *_nominal(config)


TUNING_RUNS: Mapping[str, Scenario] = {
    "T-setpoint": Scenario(_tuning_setpoint),
    "T-disturbance": Scenario(_tuning_disturbance),
}


# --- Metrics. All errors are of the true output now, not of the reading.


def tracking_error(run: Trajectory, first: int = 0) -> float:
    """Primary metric E, % Fe: RMSE of grade and weighted recovery together."""
    grade, recovery = output_rmse(run, first)
    return math.hypot(grade, RECOVERY_WEIGHT * recovery)


def output_rmse(run: Trajectory, first: int = 0) -> tuple[float, float]:
    grade, recovery = np.sqrt(np.mean((run.output - run.reference)[first:] ** 2, axis=0))
    return float(grade), float(recovery)


def largest_error(run: Trajectory, first: int = 0) -> tuple[float, float]:
    grade, recovery = np.abs(run.output - run.reference)[first:].max(axis=0)
    return float(grade), float(recovery)


def share_below(run: Trajectory, requirement: float, first: int = 0) -> float:
    """Share of steps with the grade below the requirement."""
    return float(np.mean(run.output[first:, 0] < requirement))


def unavoidable_share(setup: Setup, first: int = 0) -> float:
    """Share of steps at which no steady state reaches the required grade."""
    highest = {ore: reachable_grade(setup.config, ore)[1] for ore in set(setup.disturbances.ore)}
    best = np.array([highest[ore] for ore in setup.disturbances.ore])
    best = best + setup.disturbances.drift[:, 0]
    return float(np.mean(best[first:] < setup.config["grade_requirement"].value))


def input_travel(run: Trajectory, setup: Setup, first: int = 0) -> tuple[float, float]:
    """Mean absolute move of density and flow per step, in units of their move limits."""
    inputs = np.vstack([setup.initial_input, run.applied])
    limits = [setup.config[f"{name}_move_limit"].value for name in ("density", "flow")]
    density, flow = np.abs(np.diff(inputs[:, 1:], axis=0))[first:].mean(axis=0) / limits
    return float(density), float(flow)


def overloaded_share(run: Trajectory, setup: Setup, first: int = 0) -> float:
    """Share of steps with the solids load above the rating, flow disturbance included."""
    load = SolidsLoad(setup.config)
    flows = run.applied[:, 2] + setup.disturbances.flow
    over = [
        flow > load.max_flow(float(density))
        for density, flow in zip(run.applied[:, 1], flows, strict=True)
    ]
    return float(np.mean(over[first:]))


def step_response(run: Trajectory, start: int, stop: int) -> tuple[float, float]:
    """Overshoot, % of the step, and steps until 95 % of it, for a step of the grade setpoint.

    ``start`` is the first step with the new setpoint and ``stop`` the end of the part looked
    at. The time is infinite if 95 % is not reached.
    """
    old, new = run.reference[start - 1, 0], run.reference[start, 0]
    done = (run.output[start:stop, 0] - old) / (new - old)
    reached = np.flatnonzero(done >= 0.95)
    time = float(reached[0] + 1) if reached.size else math.inf
    return float(100 * max(0.0, done.max() - 1)), time


def filter_counts(accepted: ArrayLike, outlier: Array) -> tuple[int, int, int]:
    """Rejected outliers, all rejected readings and all outliers that a controller saw.

    Step k of a controller judges the reading that step k - 1 of the process returned.
    """
    rejected = ~np.asarray(accepted, dtype=np.bool_)[1:]
    seen = outlier[:-1] > 0
    return int(np.sum(rejected & seen)), int(rejected.sum()), int(seen.sum())


# --- Decision


class Verdict(StrEnum):
    BETTER = "better"
    WORSE = "worse"
    SAME = "no relevant difference"
    OPEN = "inconclusive"


def paired_differences(method: ArrayLike, other: ArrayLike) -> Array:
    """Method minus other for every seed. A failed run has an infinite error; two are equal."""
    a, b = np.asarray(method, dtype=np.float64), np.asarray(other, dtype=np.float64)
    if a.shape != b.shape or np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("errors must be paired and not NaN")
    difference = np.zeros_like(a)
    np.subtract(a, b, out=difference, where=~(np.isinf(a) & np.isinf(b)))
    return difference


def median_interval(values: ArrayLike, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """Interval of the median from order statistics, with at least the given confidence.

    Exact for any continuous distribution; no resampling.
    """
    x = np.sort(np.asarray(values, dtype=np.float64))
    # The interval from rank r to n + 1 - r misses the median with 2 P(Bin(n, 1/2) < r).
    miss = 1 - confidence
    ranks = [r for r in range(1, x.size // 2 + 1) if 2 * binom.cdf(r - 1, x.size, 0.5) <= miss]
    if not ranks:
        raise ValueError(f"{x.size} values are too few for {confidence:.0%}")
    return float(x[ranks[-1] - 1]), float(x[-ranks[-1]])


def verdict(low: float, high: float) -> Verdict:
    """Decision on a difference of E (method minus other) from its interval."""
    if high < -RELEVANT_DIFFERENCE:
        return Verdict.BETTER
    if low > RELEVANT_DIFFERENCE:
        return Verdict.WORSE
    if low >= -RELEVANT_DIFFERENCE and high <= RELEVANT_DIFFERENCE:
        return Verdict.SAME
    return Verdict.OPEN


# --- Sensitivity analysis


@dataclass(frozen=True, slots=True)
class Variant:
    """Other parameter values of the process.

    With ``retune`` the methods are identified and tuned again for them. Otherwise they keep
    the nominal tuning. With ``known`` false they keep the nominal configuration too, so the
    lag and dead time in their predictions are wrong.
    """

    values: Mapping[str, float]
    scenarios: tuple[str, ...] = ("S2", "S3", "S4-down", "S4-up")
    retune: bool = True
    known: bool = True

    def config(self, nominal: Config) -> Config:
        return recalibrate(nominal.with_values(**self.values))


_ENDS: Mapping[str, tuple[float, ...]] = {
    "dead_time": (60.0, 180.0),
    "time_constant": (30.0, 480.0),
    "grade_noise_std": (0.7, 2.6),
    "recovery_noise_std": (0.5, 7.4),
    "noise_correlation": (0.0,),
    "density_move_limit": (10.0, 40.0),
    "flow_move_limit": (25.0, 100.0),
    "grade_density_curvature": (0.5e-4, 4.0e-4),
    "grade_flow_slope": (-0.01, 0.01),
    "recovery_density_slope": (-5e-4, 5e-4),
    "recovery": (74.0, 92.0),
}
_MISMATCHED = ("dead_time", "time_constant")
_NO_RETUNE: Mapping[str, tuple[Mapping[str, float], tuple[str, ...]]] = {
    "drift smallest": ({"grade_drift": 3.0, "recovery_drift": 5.0}, ("S4-down", "S4-up")),
    "drift largest": ({"grade_drift": 5.0, "recovery_drift": 8.0}, ("S4-down", "S4-up")),
    "drift opposite": ({}, tuple(OPPOSITE_DRIFT)),
    "outlier_scale=3": ({"outlier_scale": 3.0}, ("S5-outliers", "S5-rare")),
    "outlier_scale=6": ({"outlier_scale": 6.0}, ("S5-outliers", "S5-rare")),
    "stuck_sensor_steps=3": ({"stuck_sensor_steps": 3.0}, ("S5-stuck",)),
    "stuck_sensor_steps=16": ({"stuck_sensor_steps": 16.0}, ("S5-stuck",)),
    "ore Q nearest": (
        {
            "ore_q_grade_max": 69.5,
            "ore_q_grade_field_slope": 20.0,
            "ore_q_grade_field_midpoint": 0.181,
            "ore_q_optimal_density": 1400.0,
        },
        ("ORE",),
    ),
    "ore Q farthest": (
        {
            "ore_q_grade_max": 67.5,
            "ore_q_grade_field_slope": 4.0,
            "ore_q_grade_field_midpoint": 0.181,
            "ore_q_optimal_density": 1500.0,
        },
        ("ORE",),
    ),
}

VARIANTS: Mapping[str, Variant] = {
    **{f"{name}={v:g}": Variant({name: v}) for name, ends in _ENDS.items() for v in ends},
    **{
        f"optimal_density={peak:g}, pulp_density={density:g}": Variant(
            {"optimal_density": peak, "pulp_density": density}
        )
        for peak in (1350.0, 1450.0)
        for density in (1400.0, peak)
    },
    **{
        f"{name}={v:g}, unknown": Variant({name: v}, retune=False, known=False)
        for name in _MISMATCHED
        for v in _ENDS[name]
    },
    **{name: Variant(v, runs, retune=False) for name, (v, runs) in _NO_RETUNE.items()},
}


def applicable(variant: Variant, nominal: Config) -> tuple[str, ...]:
    """Scenarios of a variant whose setpoints can be built; S2 may have no reachable pair."""
    try:
        common_recovery(variant.config(nominal), S2_GRADES)
    except ValueError:
        return tuple(name for name in variant.scenarios if name != "S2")
    return variant.scenarios


def report() -> str:
    """Figures quoted in PROTOCOL.md."""
    config = load_config()
    lines = []
    for name, scenario in {**SCENARIOS, **OPPOSITE_DRIFT, **TUNING_RUNS}.items():
        setup = scenario.setup(name, config, TUNING_SEEDS[0])
        points = [tuple(row) for row in np.round(setup.reference, 2).tolist()]
        lines.append(
            f"{name}: {len(points)} steps, setpoints {list(dict.fromkeys(points))}, "
            f"requirement out of reach {100 * unavoidable_share(setup, scenario.first):.0f} %"
        )
    lines.append(f"highest common recovery in S2: {common_recovery(config, S2_GRADES):.2f} %")
    for confidence in (CONFIDENCE, FAMILY_CONFIDENCE):
        n = len(EVALUATION_SEEDS)
        low, _ = median_interval(np.arange(1, n + 1), confidence)
        real = 1 - 2 * binom.cdf(low - 1, n, 0.5)
        lines.append(f"{confidence:.0%} interval: ranks {low:.0f}, {n + 1 - low:.0f}; {real:.2%}")
    for name, variant in VARIANTS.items():
        changed = variant.config(config)
        runs = applicable(variant, config)
        text = f"{name}: {', '.join(runs)}"
        if "S2" in runs:
            text += f"; S2 recovery {common_recovery(changed, S2_GRADES) - S2_RECOVERY_MARGIN:.1f}"
        elif "S2" in variant.scenarios:
            text += "; no S2"
        lines.append(text)
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
