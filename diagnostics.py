"""Exploratory checks made after the results were known: ``uv run python diagnostics.py``.

They look for reasons behind the results and decide nothing. Seeds are not those of the protocol,
except in the second check, which repeats the tuning runs. Writes ``results/DIAGNOSTICS.md``.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from magsep.config import load_config
from magsep.experiment import COMPARED, NOMINAL, PARTS, Models, load_best
from magsep.methods import METHODS
from magsep.protocol import (
    MAIN_METHOD,
    SCENARIOS,
    TUNING_RUNS,
    TUNING_SEEDS,
    share_below,
    tracking_error,
)
from magsep.simulation import simulate

SEEDS = tuple(range(5000, 5010))
NAMES = ("S1", "S2", "S3", "S4-up")
FACTORS = (3.0, 10.0, 30.0, 100.0)  # of the recovery weight; the tuning allowed up to 10


def noise(method: str) -> list[str]:
    """Median E with and without noise in the readings, for the same models and values."""
    config, models = load_config(), Models(METHODS[method], load_config())
    values, cells = load_best(PARTS, NOMINAL, method), [method]
    for name in NAMES:
        scenario, medians = SCENARIOS[name], []
        for noisy in (True, False):
            errors = []
            for seed in SEEDS:
                setup = scenario.setup(name, config, seed)
                controller = models.controller(scenario, seed, values)
                run = simulate(setup.process(), controller, setup.reference, noisy=noisy)
                errors.append(tracking_error(run, scenario.first))
            medians.append(f"{np.median(errors):.2f}")
        cells.append(" / ".join(medians))
    return cells


def requirement(job: tuple[str, float]) -> list[str]:
    """Median E, and the share of steps below 65 % Fe, if the method is told another limit."""
    method, limit = job
    nominal = load_config()
    models = Models(METHODS[method], nominal.with_values(grade_requirement=limit))
    values, cells = load_best(PARTS, NOMINAL, method), [method, f"{limit:g}"]
    for name in NAMES:
        scenario, errors, below = SCENARIOS[name], [], []
        for seed in SEEDS:
            setup = scenario.setup(name, nominal, seed)
            controller = models.controller(scenario, seed, values)
            run = simulate(setup.process(), controller, setup.reference)
            errors.append(tracking_error(run, scenario.first))
            below.append(share_below(run, nominal["grade_requirement"].value, scenario.first))
        cells.append(f"{np.median(errors):.2f} ({100 * np.median(below):.0f} %)")
    return cells


def weight(job: tuple[str, float]) -> float:
    """Tuning score with another recovery weight and the other tuned values kept."""
    method, factor = job
    config, models = load_config(), Models(METHODS[method], load_config())
    values = {**load_best(PARTS, NOMINAL, method), "recovery_weight_factor": factor}
    errors = []
    for seed in TUNING_SEEDS:
        for name, scenario in TUNING_RUNS.items():
            setup = scenario.setup(name, config, seed)
            controller = models.controller(scenario, seed, values)
            run = simulate(setup.process(), controller, setup.reference)
            errors.append(tracking_error(run, scenario.first))
    return float(np.mean(errors))


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]] + [""]


def main() -> None:
    predictive = [m for m in COMPARED if "pid" not in m]
    jobs = [(m, f) for m in predictive for f in FACTORS]
    with ProcessPoolExecutor(os.cpu_count(), initializer=threadpool_limits, initargs=(1,)) as pool:
        scores = dict(zip(jobs, pool.map(weight, jobs), strict=True))
        limits = [(m, x) for m in predictive for x in (65.0, 60.0)]
        limited = list(pool.map(requirement, limits))
        rows = list(pool.map(noise, COMPARED))
    lines = [
        "# Exploratory checks",
        "",
        "Written by `diagnostics.py` after the results were known; do not edit.",
        "",
        "## Error with and without noise in the readings",
        "",
        f"Median E over {len(SEEDS)} seeds (5000-5009), % Fe: with noise / without.",
        "",
        *table(["Method", *NAMES], rows),
        "## Lower soft limit of the grade",
        "",
        "Median E, % Fe, and median share of steps below 65 % Fe, over the same seeds. The "
        "predictive methods know the limit of 65 % Fe; with 60 it hardly acts. Values of the "
        "tuning are kept.",
        "",
        *table(["Method", "Limit, % Fe", *NAMES], limited),
        "## Recovery weight beyond the tuning range",
        "",
        "Mean E of the tuning runs, % Fe. The other tuned values are kept; the range of the "
        f"tuning ended at 10. Values chosen for {MAIN_METHOD} are in TABLES.md.",
        "",
        *table(
            ["Method", *(f"x {f:g}" for f in FACTORS)],
            [[m, *(f"{scores[m, f]:.3f}" for f in FACTORS)] for m in predictive],
        ),
    ]
    Path("results/DIAGNOSTICS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
