"""Runner of the comparison fixed in PROTOCOL.md.

``python -m magsep.experiment`` tunes and evaluates everything, measures the step times and
writes the report. Finished parts are files in ``results/parts`` and are not computed again,
so an interrupted run continues. ``--shard 3/16`` computes one of 16 shares, for several machines.

A part belongs to the code that made it: it carries a fingerprint of the sources, and a part with
another fingerprint is computed again.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from magsep.adaptation import AdaptiveController
from magsep.config import Config, load_config
from magsep.methods import METHODS, Builder, Method, with_bandwidth
from magsep.protocol import (
    BANDWIDTH_FACTORS,
    BASELINE_METHODS,
    EVALUATION_SEEDS,
    MAIN_METHOD,
    OPPOSITE_DRIFT,
    S2_STEPS,
    SCENARIOS,
    SEARCH_SEED,
    TIMING_SEEDS,
    TUNING_BUDGET,
    TUNING_RUNS,
    TUNING_SEEDS,
    VARIANTS,
    Scenario,
    applicable,
    filter_counts,
    input_travel,
    largest_error,
    output_rmse,
    overloaded_share,
    share_below,
    step_response,
    tracking_error,
)
from magsep.simulation import Controller, Trajectory, simulate
from magsep.statics import Array
from magsep.tuning import Values, tune

PARTS = Path("results/parts")
NOMINAL = "nominal"
HELD = "held"  # the initial input for the whole run
COMPARED = (MAIN_METHOD, *BASELINE_METHODS)
BANDWIDTH_METHODS = ("kmpc-dynamic", MAIN_METHOD)
BANDWIDTH_SCENARIOS = ("S2", "S3")
FILTER_SCENARIOS = ("S5-outliers", "S5-rare")
ALL_SCENARIOS: Mapping[str, Scenario] = {**SCENARIOS, **OPPOSITE_DRIFT}

ERRORS = ("E", "rmse_grade", "rmse_recovery", "largest_grade", "largest_recovery")
METRICS = (*ERRORS, "below", "travel_density", "travel_flow", "overload")
STEPS = ("overshoot_up", "time_up", "overshoot_down", "time_down")
COUNTS = ("hits", "rejected", "outliers")


@dataclass(frozen=True, slots=True)
class Budget:
    """Size of the experiment; tests use a smaller one with other seeds."""

    tuning_seeds: tuple[int, ...] = TUNING_SEEDS
    evaluations: int = TUNING_BUDGET
    seeds: tuple[int, ...] = EVALUATION_SEEDS
    scenarios: tuple[str, ...] | None = None  # None: all


class HeldInput:
    """Not a method: keeps the input that is applied at the start."""

    def command(self, measured: Array, applied: Array, reference: Array) -> Array:
        return np.array(applied)


class Models:
    """Identified models of one method, one per kind of data and seed."""

    def __init__(self, method: Method, config: Config) -> None:
        self._method, self._config = method, config
        self._builders: dict[tuple[object, int], Builder] = {}

    def controller(self, scenario: Scenario, seed: int, values: Values) -> Controller:
        key = (scenario.data, seed)
        if key not in self._builders:
            data = scenario.training(self._config, seed)
            self._builders[key] = self._method.prepare(self._config, data)
        return self._builders[key](values)


def tune_method(method: Method, config: Config, budget: Budget) -> dict[str, Any]:
    """Search with the budget of the protocol; a failed run makes the score infinite."""
    models, errors = Models(method, config), []

    def score(values: Values) -> float:
        scores = []
        for seed in budget.tuning_seeds:
            for name, scenario in TUNING_RUNS.items():
                setup = scenario.setup(name, config, seed)
                try:
                    controller = models.controller(scenario, seed, values)
                    run = simulate(setup.process(), controller, setup.reference)
                    scores.append(_finite(tracking_error(run, scenario.first)))
                except Exception as error:
                    errors.append(f"{name}, seed {seed}, {dict(values)}: {error!r}")
                    return math.inf
        return float(np.mean(scores))

    result = tune(method.space, score, budget.evaluations, SEARCH_SEED)
    return {
        "best": result.best,
        "values": result.values,
        "scores": result.scores,
        "errors": errors,
    }


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("the error is not finite")
    return value


def evaluate(
    models: Models | None,
    values: Values,
    config: Config,
    names: Sequence[str],
    seeds: Sequence[int],
    *,
    bands: bool = False,
) -> dict[str, Any]:
    """Metrics of every scenario, one value per seed; without models the input is held.

    ``config`` is that of the process. With ``bands`` the quartiles of the runs are kept too.
    """
    return {
        name: _evaluate_scenario(models, values, config, name, seeds, bands=bands) for name in names
    }


def _evaluate_scenario(
    models: Models | None,
    values: Values,
    config: Config,
    name: str,
    seeds: Sequence[int],
    *,
    bands: bool,
) -> dict[str, Any]:
    scenario = ALL_SCENARIOS[name]
    columns: dict[str, list[float]] = {}
    errors: dict[str, str] = {}
    runs: list[Trajectory] = []

    def controller(seed: int) -> Controller:
        return HeldInput() if models is None else models.controller(scenario, seed, values)

    def record(seed: int, names: Sequence[str], run: Callable[[], Sequence[float]]) -> None:
        try:
            results = [float(value) for value in run()]
        except Exception as error:
            errors[f"{seed}: {names[0]}"] = repr(error)
            results = [math.inf] * len(names)
        for column, value in zip(names, results, strict=True):
            columns.setdefault(column, []).append(value)

    for seed in seeds:
        setup = scenario.setup(name, config, seed)

        def noisy(seed: int = seed, setup: Any = setup) -> list[float]:
            used = controller(seed)
            run = simulate(setup.process(), used, setup.reference)
            runs.append(run)
            first = scenario.first
            results = [
                _finite(tracking_error(run, first)),
                *output_rmse(run, first),
                *largest_error(run, first),
                share_below(run, config["grade_requirement"].value, first),
                *input_travel(run, setup, first),
                overloaded_share(run, setup, first),
            ]
            if name in FILTER_SCENARIOS:
                accepted = np.ones(len(run.output), dtype=np.bool_)
                if isinstance(used, AdaptiveController):
                    accepted = np.array([step.accepted for step in used.steps])
                results += filter_counts(accepted, setup.disturbances.outlier)
            return results

        def quiet(seed: int = seed, setup: Any = setup) -> list[float]:
            run = simulate(setup.process(), controller(seed), setup.reference, noisy=False)
            up, down = S2_STEPS
            return [*step_response(run, up, down), *step_response(run, down, len(run.output))]

        record(seed, METRICS + (COUNTS if name in FILTER_SCENARIOS else ()), noisy)
        if name == "S2":
            record(seed, STEPS, quiet)

    result: dict[str, Any] = {"metrics": columns, "errors": errors}
    if bands and runs:
        outputs = np.quantile([run.output for run in runs], [0.25, 0.5, 0.75], axis=0)
        inputs = np.median([run.applied[:, 1:] for run in runs], axis=0)
        result["bands"] = {
            "output": np.round(outputs, 2).tolist(),
            "input": np.round(inputs, 1).tolist(),
        }
    return result


# --- Units of work and their files


@dataclass(frozen=True, slots=True, order=True)
class Unit:
    """One tuning and everything that uses its values."""

    tuned_for: str  # NOMINAL or the name of a variant
    method: str


def units() -> list[Unit]:
    """All units, the longest first."""
    nominal = [Unit(NOMINAL, method) for method in (HELD, *METHODS)]
    retuned = [Unit(v, m) for v, variant in VARIANTS.items() if variant.retune for m in COMPARED]
    # Rough step times, ms: only the order matters.
    cost = {"nmpc": 4.0, "lmpc": 1.5, "neural-mpc": 1.5, "kmpc-static": 1.5, "kmpc-dynamic": 1.5}

    def key(unit: Unit) -> tuple[float, bool]:
        slow = 9.0 if unit.method.startswith("kmpc") else 0.1
        return -cost.get(unit.method, slow), unit.tuned_for != NOMINAL

    return sorted(nominal + retuned, key=key)


def slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in ".-=" else "_" for c in name)


def part_path(root: Path, kind: str, group: str, method: str) -> Path:
    return root / kind / slug(group) / f"{method}.json"


def fingerprint() -> str:
    """Hash of everything in the package that can change a result."""
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in {".py", ".toml"} and path.name != "report.py":
            digest.update(path.relative_to(package).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def provenance() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
        check=False,
    ).stdout.strip()
    return {
        "fingerprint": fingerprint(),
        "commit": commit or "unknown",
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "osqp")},
    }


def _encode(value: Any) -> Any:
    """Six digits are kept, and an infinite number becomes null."""
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_encode(item) for item in value]
    return value


def save(path: Path, content: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    text = json.dumps(_encode(content), separators=(",", ":"), allow_nan=False)
    temporary.write_text(text + "\n")
    temporary.replace(path)


def load(path: Path) -> dict[str, Any] | None:
    """Content of a part, or None if it is absent or made by other code."""
    if not path.exists():
        return None
    content: dict[str, Any] = json.loads(path.read_text())
    return content if content["provenance"]["fingerprint"] == fingerprint() else None


def run_unit(unit: Unit, root: Path, budget: Budget) -> str:
    """Compute what is missing in a unit and return a line for the log."""
    started = time.perf_counter()
    origin = {"provenance": provenance()}
    nominal = load_config()
    variant = VARIANTS.get(unit.tuned_for)
    config = nominal if variant is None else variant.config(nominal)

    def chosen(names: Sequence[str]) -> tuple[str, ...]:
        return tuple(n for n in names if budget.scenarios is None or n in budget.scenarios)

    def part(group: str, compute: Callable[[], dict[str, Any]], kind: str = "runs") -> Any:
        path = part_path(root, kind, group, unit.method)
        content = load(path)
        if content is None:
            content = {**origin, **compute()}
            save(path, content)
        return content

    if unit.method == HELD:
        part(
            NOMINAL,
            lambda: {
                "scenarios": evaluate(None, {}, nominal, chosen(tuple(SCENARIOS)), budget.seeds)
            },
        )
        return f"{unit}: {time.perf_counter() - started:.0f} s"

    method = METHODS[unit.method]
    # The unrounded values are used only if the file is new, so take those of the file always.
    part(unit.tuned_for, lambda: tune_method(method, config, budget), "tuning")
    values = load_best(root, unit.tuned_for, unit.method)
    models = Models(method, config)

    def runs(
        process: Config, names: Sequence[str], used: Models = models, bands: bool = False
    ) -> dict[str, Any]:
        found = evaluate(used, values, process, chosen(names), budget.seeds, bands=bands)
        return {"scenarios": found}

    if variant is not None:
        part(unit.tuned_for, lambda: runs(config, applicable(variant, nominal)))
        return f"{unit}: {time.perf_counter() - started:.0f} s"

    part(
        NOMINAL,
        lambda: runs(nominal, tuple(SCENARIOS), bands=unit.method in COMPARED),
    )
    if unit.method in BANDWIDTH_METHODS:
        for factor in BANDWIDTH_FACTORS:
            changed = Models(with_bandwidth(unit.method, factor), nominal)
            part(
                f"S7 bandwidth={factor:g}",
                lambda used=changed: runs(nominal, BANDWIDTH_SCENARIOS, used),  # type: ignore[misc]
            )
    if unit.method in COMPARED:
        for name, other in VARIANTS.items():
            if other.retune:
                continue
            # The models are identified from steady states. Nothing in these variants changes
            # the data or, unless the methods are not to know it, the prediction.
            part(
                name,
                lambda v=other: runs(v.config(nominal), applicable(v, nominal)),  # type: ignore[misc]
            )
    return f"{unit}: {time.perf_counter() - started:.0f} s"


def load_best(root: Path, group: str, method: str) -> dict[str, float]:
    content = load(part_path(root, "tuning", group, method))
    if content is None:
        raise FileNotFoundError(f"{method} is not tuned for {group}")
    best: dict[str, float] = content["best"]
    return best


def measure_times(root: Path) -> None:
    """Wall time of ``command`` in S2, one process and one thread."""
    config, scenario = load_config(), SCENARIOS["S2"]
    results = {}
    with threadpool_limits(1):
        for name, method in METHODS.items():
            values, models = load_best(root, NOMINAL, name), Models(method, config)
            seconds: list[float] = []
            for seed in TIMING_SEEDS:
                timed = _Timed(models.controller(scenario, seed, values), seconds)
                setup = scenario.setup("S2", config, seed)
                simulate(setup.process(), timed, setup.reference)
            results[name] = [1e3 * float(x) for x in np.percentile(seconds, [50, 95])]
    machine = {"processor": _processor(), "cores": os.cpu_count()}
    save(
        root / "timing.json",
        {"provenance": provenance(), "machine": machine, "milliseconds": results},
    )


@dataclass(frozen=True, slots=True)
class _Timed:
    controller: Controller
    seconds: list[float]

    def command(self, measured: Array, applied: Array, reference: Array) -> Array:
        started = time.perf_counter()
        result = self.controller.command(measured, applied, reference)
        self.seconds.append(time.perf_counter() - started)
        return result


def _processor() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _one_thread() -> None:
    threadpool_limits(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--output", type=Path, default=PARTS)
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    parser.add_argument("--shard", metavar="I/N", help="only share I (from 1) of N, no report")
    arguments = parser.parse_args()
    work = units()
    if arguments.shard:
        index, count = (int(part) for part in arguments.shard.split("/"))
        if not 1 <= index <= count:
            parser.error("the share must be from 1 to N")
        work = work[index - 1 :: count]
    with ProcessPoolExecutor(arguments.processes, initializer=_one_thread) as pool:
        jobs = [pool.submit(run_unit, unit, arguments.output, Budget()) for unit in work]
        for done, job in enumerate(as_completed(jobs), 1):
            print(f"[{done}/{len(jobs)}] {job.result()}", flush=True)
    if not arguments.shard:
        if load(arguments.output / "timing.json") is None:
            measure_times(arguments.output)
        from magsep.report import write

        write(arguments.output)


if __name__ == "__main__":
    main()
