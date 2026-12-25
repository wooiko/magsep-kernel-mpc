"""Checks of the comparison made after its results were known: ``uv run python verification.py``.

They decide nothing and change no verdict of PROTOCOL.md. They ask how much of the results is due
to one short search of the tuning, to the numerics of one machine, and to noise in the correction.
Finished jobs are kept in ``results/verification``. Writes ``results/VERIFICATION.md``.
"""

import json
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from magsep.adaptation import AdaptiveController
from magsep.config import Config, load_config
from magsep.experiment import COMPARED, NOMINAL, PARTS, Models, evaluate, load, load_best, part_path
from magsep.methods import METHODS
from magsep.protocol import (
    BASELINE_METHODS,
    CONFIDENCE,
    EVALUATION_SEEDS,
    FAMILY_CONFIDENCE,
    MAIN_METHOD,
    SCENARIOS,
    SEARCH_SEED,
    TUNING_BUDGET,
    TUNING_RUNS,
    TUNING_SEEDS,
    VARIANTS,
    median_interval,
    paired_differences,
    tracking_error,
    verdict,
)
from magsep.report import VERDICT_LETTER, table
from magsep.simulation import Trajectory, simulate
from magsep.statics import Array
from magsep.tuning import Values, tune

STORE = Path("results/verification")
SEARCHES = (2001, 2002, 2003)  # the protocol used 2000
SEARCHED = (*COMPARED, "kmpc-dynamic")
FAMILY = ("kmpc-dynamic", "kmpc-dynamic-window", "kmpc-dynamic-filter", "kmpc-dynamic-full")
CHANNEL_SEEDS = tuple(range(5000, 5010))  # those of diagnostics.py
CHANNEL_SCENARIOS = ("S2", "S3", "S4-up")
# Values of the tuning that ended at a limit of their range, and what is tried beyond it.
BEYOND = (
    ("pid", "grade_derivative_time", (240.0, 480.0)),
    ("adaptive-pid", "tracking", (1e-5, 0.0)),
    ("lmpc", "density_move_factor", (1000.0,)),
)
RETUNED = tuple(name for name, variant in VARIANTS.items() if variant.retune)
LOW_LIMIT = 60.0  # % Fe; the soft limit of the grade hardly acts there
CHANNELS = ((True, True), (False, True), (True, False), (False, False))


def mean_score(method: str, values: Values, models: Models, config: Config | None = None) -> float:
    """Tuning score of the protocol."""
    config, errors = config or load_config(), []
    for seed in TUNING_SEEDS:
        for name, scenario in TUNING_RUNS.items():
            setup = scenario.setup(name, config, seed)
            run = simulate(
                setup.process(), models.controller(scenario, seed, values), setup.reference
            )
            errors.append(tracking_error(run, scenario.first))
    return float(np.mean(errors))


def search(method: str, seed: int) -> dict[str, Any]:
    """The tuning of the protocol with another seed of the search."""
    models = Models(METHODS[method], load_config())
    found = tune(
        METHODS[method].space, lambda v: mean_score(method, v, models), TUNING_BUDGET, seed
    )
    return {"best": found.best, "score": found.best_score}


def errors_of(method: str, values: Values) -> dict[str, list[float]]:
    """E in every nominal scenario for every evaluation seed."""
    config = load_config()
    models = Models(METHODS[method], config)
    found = evaluate(models, values, config, tuple(SCENARIOS), EVALUATION_SEEDS)
    return {name: result["metrics"]["E"] for name, result in found.items()}


def channel(name: str, correction: bool, adaptation: bool, limit: float | None = None) -> float:
    """Median E if noise reaches only the correction of the predictions, or only the adaptation."""
    config, scenario = load_config(), SCENARIOS[name]
    told = config if limit is None else config.with_values(grade_requirement=limit)
    models, errors = Models(METHODS[MAIN_METHOD], told), []
    values = load_best(PARTS, NOMINAL, MAIN_METHOD)
    for seed in CHANNEL_SEEDS:
        setup = scenario.setup(name, config, seed)
        process, used = setup.process(), models.controller(scenario, seed, values)
        assert isinstance(used, AdaptiveController)
        inner = used.controller
        plain, seen = inner.command, {"reading": process.initial.measured}

        def command(
            measured: Array | None,
            applied: Array,
            reference: Array,
            plain: Any = plain,
            seen: Any = seen,
        ) -> Array:
            reading = None if measured is None else seen["reading"]
            return np.asarray(plain(reading, applied, reference))

        inner.command = command  # type: ignore[method-assign]
        sample, samples = process.initial, []
        for reference in setup.reference:
            seen["reading"] = sample.measured if correction else sample.clean
            reading = sample.measured if adaptation else sample.clean
            sample = process.step(used.command(reading, sample.applied, reference))
            samples.append(sample)
        run = Trajectory(
            reference=setup.reference,
            applied=np.array([s.applied for s in samples]),
            output=np.array([s.output for s in samples]),
            clean=np.array([s.clean for s in samples]),
            measured=np.array([s.measured for s in samples]),
        )
        errors.append(tracking_error(run, scenario.first))
    return float(np.median(errors))


# --- Jobs and their files


def kept(name: str) -> Any:
    path = STORE / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_job(name: str) -> str:
    """``kind, arguments`` joined by a comma; does nothing if the file is there."""
    if kept(name) is not None:
        return name
    kind, *rest = name.split(",")
    content: Any
    if kind == "search":
        content = search(rest[0], int(rest[1]))
    elif kind == "searched":
        content = errors_of(rest[0], kept(f"search,{rest[0]},{rest[1]}")["best"])
    elif kind == "same-values":
        content = errors_of(rest[0], load_best(PARTS, NOMINAL, MAIN_METHOD))
    elif kind == "again":
        content = errors_of(rest[0], load_best(PARTS, NOMINAL, rest[0]))
    elif kind == "channel":
        content = channel(rest[0], rest[1] == "True", rest[2] == "True")
    elif kind == "clean-low-limit":
        content = channel(rest[0], False, False, LOW_LIMIT)
    elif kind == "nominal-values":
        config = VARIANTS[",".join(rest)].config(load_config())
        values = load_best(PARTS, NOMINAL, MAIN_METHOD)
        content = mean_score(MAIN_METHOD, values, Models(METHODS[MAIN_METHOD], config), config)
    elif kind == "beyond":
        values = {**load_best(PARTS, NOMINAL, rest[0]), rest[1]: float(rest[2])}
        content = mean_score(rest[0], values, Models(METHODS[rest[0]], load_config()))
    else:
        raise ValueError(f"unknown job {name}")
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / f"{name}.json").write_text(json.dumps(content))
    return name


def stored(method: str) -> dict[str, list[float]]:
    """E of the comparison."""
    part = load(part_path(PARTS, "runs", NOMINAL, method))
    assert part is not None
    return {name: part["scenarios"][name]["metrics"]["E"] for name in SCENARIOS}


def compare(a: Mapping[str, Any], b: Mapping[str, Any], name: str, confidence: float) -> str:
    d = paired_differences(a[name], b[name])
    return f"{np.median(d):+.2f} {VERDICT_LETTER[verdict(*median_interval(d, confidence))]}"


def _retuned() -> list[list[str]]:
    rows = []
    for name in RETUNED:
        original = load(part_path(PARTS, "tuning", name, MAIN_METHOD))
        assert original is not None
        own = min(s for s in original["scores"] if s is not None)
        nominal = kept(f"nominal-values,{name}")
        rows.append([name, f"{own:.3f}", f"{nominal:.3f}", f"{own - nominal:+.3f}"])
    return rows


def report() -> str:
    names = tuple(SCENARIOS)
    lines = [
        "# Verification",
        "",
        "Written by `verification.py` after the results were known; do not edit. Letters: "
        "B better, W worse, = no relevant difference, ? inconclusive, by the rule of "
        "[`PROTOCOL.md`](../PROTOCOL.md).",
        "",
        "## Other seeds of the tuning search",
        "",
        "Best tuning score, % Fe, with the same space, runs and budget of "
        f"{TUNING_BUDGET} evaluations. The comparison used the search seed {SEARCH_SEED}.",
        "",
    ]
    rows = []
    for method in SEARCHED:
        original = load(part_path(PARTS, "tuning", NOMINAL, method))
        assert original is not None
        scores = [min(s for s in original["scores"] if s is not None)]
        scores += [kept(f"search,{method},{seed}")["score"] for seed in SEARCHES]
        rows.append([method, *(f"{s:.3f}" for s in scores)])
    lines += table(["Method", *(str(s) for s in (SEARCH_SEED, *SEARCHES))], rows)
    lines += [
        f"Median d = E({MAIN_METHOD}) - E(baseline) and verdict, both tuned with the same "
        "search seed; evaluation seeds of the protocol.",
        "",
    ]
    rows = []
    for baseline in BASELINE_METHODS:
        for seed in (SEARCH_SEED, *SEARCHES):
            ours, theirs = (
                stored(m) if seed == SEARCH_SEED else kept(f"searched,{m},{seed}")
                for m in (MAIN_METHOD, baseline)
            )
            cells = [compare(ours, theirs, name, FAMILY_CONFIDENCE) for name in names]
            rows.append([baseline, str(seed), *cells])
    lines += table(["Baseline", "Search", *names], rows)
    lines += [
        "## Parts of the adaptation with equal tuned values",
        "",
        f"All with the values chosen for {MAIN_METHOD}; 95 % intervals. In the ablation of "
        "TABLES.md every variant has its own values.",
        "",
    ]
    errors = {m: stored(m) if m == MAIN_METHOD else kept(f"same-values,{m}") for m in FAMILY}
    rows = [
        [f"{b.removeprefix('kmpc-')} against {a.removeprefix('kmpc-')}"]
        + [compare(errors[b], errors[a], name, CONFIDENCE) for name in names]
        for a, b in (*pairwise(FAMILY), (FAMILY[0], FAMILY[-1]))
    ]
    lines += table(["Pair", *names], rows)
    lines += [
        "## Where the noise acts",
        "",
        f"Median E of {MAIN_METHOD}, % Fe, over 10 seeds (5000-5009). The reading goes to the "
        "correction of the predictions and to the adaptation (filter, window); each gets it with "
        "or without noise.",
        "",
    ]
    rows = [
        [*("noise" if x else "clean" for x in pair)]
        + [f"{kept(f'channel,{n},{pair[0]},{pair[1]}'):.2f}" for n in CHANNEL_SCENARIOS]
        for pair in CHANNELS
    ]
    low = [f"{kept(f'clean-low-limit,{n}'):.2f}" for n in CHANNEL_SCENARIOS]
    rows.append(["clean, soft limit 60 % Fe", "clean", *low])
    lines += table(["Correction", "Adaptation", *CHANNEL_SCENARIOS], rows)
    lines += [
        "## Values at a limit of the tuning range",
        "",
        "Tuning score, % Fe, beyond the range; the other tuned values are kept. The recovery "
        "weight is in DIAGNOSTICS.md.",
        "",
    ]
    rows = []
    for method, value, tried in BEYOND:
        original = load(part_path(PARTS, "tuning", NOMINAL, method))
        assert original is not None
        rows.append([method, value, f"{original['best'][value]:g}"])
        rows[-1].append(f"{min(s for s in original['scores'] if s is not None):.3f}")
        beyond = (f"{x:g}: {kept(f'beyond,{method},{value},{x:g}'):.3f}" for x in tried)
        rows[-1].append("; ".join(beyond))
    lines += table(["Method", "Value", "Chosen", "Score", "Beyond the range"], rows)
    lines += [
        "## Tuning in the changed processes",
        "",
        f"Tuning score of {MAIN_METHOD}, % Fe, in every variant that was tuned again: with the "
        "values found there and with the nominal ones. A lower score of the nominal values shows "
        "that the search in the variant missed better values.",
        "",
        *table(["Variant", "Own values", "Nominal values", "Own - nominal"], _retuned()),
        "## Neural MPC on another machine",
        "",
        "The same code, data and tuned values as in the comparison, computed again "
        "in another environment. The fit of the network is iterative and depends on rounding.",
        "",
    ]
    ours, before, again = stored(MAIN_METHOD), stored("neural-mpc"), kept("again,neural-mpc")
    rows = []
    for name in names:
        change = np.abs(np.subtract(before[name], again[name]))
        rows.append(
            [name, f"{np.median(before[name]):.2f}", f"{np.median(again[name]):.2f}"]
            + [f"{np.sum(change > 0.01)}/{change.size}"]
            + [compare(ours, x, name, FAMILY_CONFIDENCE) for x in (before, again)]
        )
    header = ["Scenario", "E before", "E again", "Seeds that differ by more than 0.01"]
    lines += table([*header, "Median d before", "Median d again"], rows)
    return "\n".join(lines)


def main() -> None:
    first = [f"channel,{n},{a},{b}" for n in CHANNEL_SCENARIOS for a, b in CHANNELS]
    first += [f"clean-low-limit,{n}" for n in CHANNEL_SCENARIOS]
    first += [f"beyond,{m},{value},{x:g}" for m, value, tried in BEYOND for x in tried]
    first += [f"nominal-values,{name}" for name in RETUNED]
    first += [f"same-values,{m}" for m in FAMILY[:-1]] + ["again,neural-mpc"]
    first += [f"search,{m},{seed}" for seed in SEARCHES for m in SEARCHED]
    second = [f"searched,{m},{seed}" for seed in SEARCHES for m in COMPARED]
    with ProcessPoolExecutor(os.cpu_count(), initializer=threadpool_limits, initargs=(1,)) as pool:
        for jobs in (first, second):
            for name in pool.map(run_job, jobs):
                print(name, flush=True)
    Path("results/VERIFICATION.md").write_text(report())


if __name__ == "__main__":
    main()
