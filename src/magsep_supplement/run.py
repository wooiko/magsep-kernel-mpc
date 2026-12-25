"""Runner of the supplementary analysis: ``python -m magsep_supplement.run``.

Methods, scenarios, seeds, budget and metrics are those of the variants "tuned again" in
PROTOCOL.md. Parts are files in ``results/supplement``, as those of ``magsep.experiment``.
"""

import argparse
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from magsep.config import load_config
from magsep.experiment import (
    COMPARED,
    METRICS,
    STEPS,
    Budget,
    HeldInput,
    provenance,
    save,
)
from magsep.experiment import fingerprint as main_fingerprint
from magsep.methods import METHODS, Builder, Method
from magsep.protocol import (
    S2_STEPS,
    SCENARIOS,
    SEARCH_SEED,
    TUNING_RUNS,
    input_travel,
    largest_error,
    output_rmse,
    overloaded_share,
    share_below,
    step_response,
    tracking_error,
)
from magsep.simulation import simulate
from magsep.tuning import Values, tune
from magsep_supplement.process import Coupling, coupled_setup, coupled_training

PARTS = Path("results/supplement")
SCENARIO_NAMES = ("S2", "S3", "S4-down", "S4-up")
HELD = "held"


def fingerprint() -> str:
    """Hash of the main code and of this package."""
    digest = hashlib.sha256(main_fingerprint().encode())
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in {".py", ".toml"}:
            digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:16]


class Models:
    """One identified model per seed. The methods get the nominal configuration.

    Their predictions keep the constant dead time, and the grey-box model of NMPC has no
    density-flow term: a plant would not know either of them.
    """

    def __init__(self, method: Method, coupling: Coupling) -> None:
        self._method, self._coupling = method, coupling
        self._config = load_config()
        self._builders: dict[int, Builder] = {}

    def build(self, seed: int) -> Builder:
        if seed not in self._builders:
            data = coupled_training(SCENARIOS["S2"], self._config, self._coupling, seed)
            self._builders[seed] = self._method.prepare(self._config, data)
        return self._builders[seed]


def tune_method(models: Models, method: Method, coupling: Coupling, budget: Budget) -> Any:
    config, errors = load_config(), []

    def score(values: Values) -> float:
        results = []
        for seed in budget.tuning_seeds:
            for name, scenario in TUNING_RUNS.items():
                try:
                    setup = coupled_setup(scenario, name, config, coupling, seed)
                    run = simulate(setup.process(), models.build(seed)(values), setup.reference)
                    results.append(tracking_error(run, scenario.first))
                except Exception as error:
                    errors.append(f"{name}, seed {seed}, {dict(values)}: {error!r}")
                    return math.inf
        mean = float(np.mean(results))
        return mean if math.isfinite(mean) else math.inf

    found = tune(method.space, score, budget.evaluations, SEARCH_SEED)
    return {"best": found.best, "values": found.values, "scores": found.scores, "errors": errors}


def evaluate(
    models: Models | None, values: Values, coupling: Coupling, seeds: Sequence[int]
) -> dict[str, Any]:
    config = load_config()
    results: dict[str, Any] = {}
    for name in SCENARIO_NAMES:
        scenario = SCENARIOS[name]
        columns: dict[str, list[float]] = {}
        errors: dict[str, str] = {}
        for seed in seeds:
            setup = coupled_setup(scenario, name, config, coupling, seed)

            def run(noisy: bool, seed: int = seed, setup: Any = setup) -> Any:
                controller = HeldInput() if models is None else models.build(seed)(values)
                return simulate(setup.process(), controller, setup.reference, noisy=noisy)

            def noisy(
                run: Callable[..., Any] = run, first: int = scenario.first, setup: Any = setup
            ) -> list[float]:
                found = run(True)
                return [
                    tracking_error(found, first),
                    *output_rmse(found, first),
                    *largest_error(found, first),
                    share_below(found, config["grade_requirement"].value, first),
                    *input_travel(found, setup.base, first),
                    overloaded_share(found, setup.base, first),
                ]

            def quiet(run: Callable[..., Any] = run) -> list[float]:
                found, (up, down) = run(False), S2_STEPS
                steps = len(found.output)
                return [*step_response(found, up, down), *step_response(found, down, steps)]

            parts: list[tuple[Sequence[str], Callable[[], list[float]]]] = [(METRICS, noisy)]
            if name == "S2":
                parts.append((STEPS, quiet))
            for names, compute in parts:
                try:
                    row = compute()
                    if names is METRICS and not np.all(np.isfinite(row)):
                        raise ValueError("a metric is not finite")
                except Exception as error:
                    errors[f"{seed}: {names[0]}"] = repr(error)
                    row = [math.inf] * len(names)
                for column, value in zip(names, row, strict=True):
                    columns.setdefault(column, []).append(value)
        results[name] = {"metrics": columns, "errors": errors}
    return results


def run_method(name: str, root: Path, budget: Budget) -> str:
    started = time.perf_counter()
    path = root / f"{name}.json"
    if path.exists() and (
        json.loads(path.read_text())["provenance"]["fingerprint"] == fingerprint()
    ):
        return f"{name}: ready"
    coupling = Coupling.load()
    content: dict[str, Any] = {"provenance": {**provenance(), "fingerprint": fingerprint()}}
    if name == HELD:
        content["scenarios"] = evaluate(None, {}, coupling, budget.seeds)
    else:
        models = Models(METHODS[name], coupling)
        content["tuning"] = tune_method(models, METHODS[name], coupling, budget)
        best = content["tuning"]["best"]
        content["scenarios"] = evaluate(models, best, coupling, budget.seeds)
    save(path, content)
    return f"{name}: {time.perf_counter() - started:.0f} s"


def _one_thread() -> None:
    threadpool_limits(1)


def run_all(root: Path = PARTS, processes: int | None = None) -> None:
    with ProcessPoolExecutor(processes or os.cpu_count(), initializer=_one_thread) as pool:
        jobs = [pool.submit(run_method, name, root, Budget()) for name in (*COMPARED, HELD)]
        for job in as_completed(jobs):
            print(job.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supplementary analysis of PROTOCOL.md")
    parser.add_argument("--output", type=Path, default=PARTS)
    parser.add_argument("--processes", type=int)
    arguments = parser.parse_args()
    run_all(arguments.output, arguments.processes)
