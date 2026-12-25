"""Tables and figures of the comparison from the finished parts.

``python -m magsep.report`` writes ``results/TABLES.md`` and ``results/figures``. It runs no
controller; the numbers quoted in RESULTS.md come from here.
"""

import argparse
import itertools
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.lines
import matplotlib.patches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from scipy.stats import norm

from magsep.config import Config, load_config
from magsep.experiment import (
    BANDWIDTH_METHODS,
    BANDWIDTH_SCENARIOS,
    COMPARED,
    FILTER_SCENARIOS,
    HELD,
    NOMINAL,
    PARTS,
    slug,
)
from magsep.methods import KERNEL_METHODS, METHODS
from magsep.protocol import (
    BANDWIDTH_FACTORS,
    BASELINE_METHODS,
    CONFIDENCE,
    EVALUATION_SEEDS,
    FAMILY_CONFIDENCE,
    MAIN_METHOD,
    RELEVANT_DIFFERENCE,
    SCENARIOS,
    TUNING_BUDGET,
    VARIANTS,
    Verdict,
    median_interval,
    paired_differences,
    unavoidable_share,
    verdict,
)
from magsep.statics import ORES, Array, StaticMap, recalibrate

matplotlib.use("Agg")

BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
VERDICT_LETTER = {
    Verdict.BETTER: "B",
    Verdict.WORSE: "W",
    Verdict.SAME: "=",
    Verdict.OPEN: "?",
}
# Drifts of opposite signs are compared with the nominal scenario of the same grade drift.
NOMINAL_SCENARIO = {"S4-grade-down": "S4-down", "S4-grade-up": "S4-up"}
FULL = {"static": "kmpc-static", "dynamic": "kmpc-dynamic"}
# Assumed coefficients of the static curves with the ends drawn in the figure. The best density
# has the ends of the protocol: at 1250 kg/m^3 the operating point cannot be kept.
CURVE_ENDS: Mapping[str, tuple[float, float] | None] = {
    "grade_min": None,
    "grade_max": None,
    "grade_field_slope": None,
    "optimal_density": (1350.0, 1450.0),
    "grade_density_curvature": None,
    "grade_flow_slope": None,
    "recovery_density_slope": None,
}


class Results:
    """All parts, checked to come from one version of the code."""

    def __init__(self, parts: Path) -> None:
        self.runs: dict[tuple[str, str], dict[str, Any]] = {}
        self.tuning: dict[tuple[str, str], dict[str, Any]] = {}
        origins = []
        for kind, target in (("runs", self.runs), ("tuning", self.tuning)):
            for path in sorted((parts / kind).glob("*/*.json")):
                content = json.loads(path.read_text())
                origins.append(content["provenance"])
                target[path.parent.name, path.stem] = content
        self.timing = json.loads((parts / "timing.json").read_text())
        origins.append(self.timing["provenance"])
        self.fingerprints = sorted({origin["fingerprint"] for origin in origins})
        self.commits = sorted({origin["commit"] for origin in origins})
        self.packages = sorted({json.dumps(o["packages"], sort_keys=True) for o in origins})
        if len(self.fingerprints) != 1:
            raise ValueError(f"the parts come from different code: {self.fingerprints}")

    def scenarios(self, group: str, method: str = MAIN_METHOD) -> tuple[str, ...]:
        return tuple(self.runs[slug(group), method]["scenarios"])

    def metric(self, group: str, method: str, scenario: str, name: str) -> Array:
        """One value per seed; null in a part is an infinite value."""
        column = self.runs[slug(group), method]["scenarios"][scenario]["metrics"][name]
        return np.array([math.inf if value is None else value for value in column])

    def difference(self, group: str, method: str, other: str, scenario: str) -> Array:
        return paired_differences(
            self.metric(group, method, scenario, "E"), self.metric(group, other, scenario, "E")
        )

    def verdict(self, group: str, other: str, scenario: str) -> Verdict:
        d = self.difference(group, MAIN_METHOD, other, scenario)
        return verdict(*median_interval(d, FAMILY_CONFIDENCE))


def quartiles(values: Array) -> tuple[float, float, float]:
    """Order statistics are interpolated only between finite values."""
    x = np.sort(values)
    if np.isfinite(x).all():
        low, middle, high = np.quantile(x, [0.25, 0.5, 0.75])
        return float(low), float(middle), float(high)
    n = x.size - 1
    return float(x[round(n / 4)]), float(x[math.ceil(n / 2)]), float(x[round(3 * n / 4)])


def spread(values: Array, digits: int = 2) -> str:
    low, middle, high = quartiles(values)
    return f"{middle:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def sensitivity(results: Results) -> dict[tuple[str, str], dict[str, Verdict]]:
    """Verdicts of every nominal scenario and baseline, by variant; the first is nominal."""
    found: dict[tuple[str, str], dict[str, Verdict]] = {}
    for baseline in BASELINE_METHODS:
        for scenario in SCENARIOS:
            found[scenario, baseline] = {NOMINAL: results.verdict(NOMINAL, baseline, scenario)}
        for variant in VARIANTS:
            for scenario in results.scenarios(variant):
                key = NOMINAL_SCENARIO.get(scenario, scenario), baseline
                found[key][variant] = results.verdict(variant, baseline, scenario)
    return found


def stability(verdicts: Mapping[str, Verdict]) -> str:
    """Robust, reversed or dependent, as defined in PROTOCOL.md."""
    if len(verdicts) == 1:
        return "nominal only"
    nominal, others = verdicts[NOMINAL], set(verdicts.values())
    if len(others) == 1:
        return "robust"
    opposite = {Verdict.BETTER: Verdict.WORSE, Verdict.WORSE: Verdict.BETTER}.get(nominal)
    return "reversed" if opposite in others else "dependent"


def decisive_variants(results: Results, baseline: str) -> list[tuple[str, int, int, int]]:
    """Variant, its scenarios, those with another verdict than nominal, those reversed."""
    total, changed, reversals = Counter[str](), Counter[str](), Counter[str]()
    for (_, other), verdicts in sensitivity(results).items():
        if other != baseline:
            continue
        for variant, found in verdicts.items():
            if variant != NOMINAL:
                pair = {NOMINAL: verdicts[NOMINAL], variant: found}
                total[variant] += 1
                changed[variant] += found is not verdicts[NOMINAL]
                reversals[variant] += stability(pair) == "reversed"
    rows = [(name, total[name], changed[name], reversals[name]) for name in VARIANTS]
    return sorted(rows, key=lambda row: (-row[3], -row[2]))


def readings_needed(shift: float, noise: float) -> int:
    """Readings before and after a change that show the shift: 5 % two-sided, power 80 %."""
    return math.ceil(2 * ((norm.ppf(0.975) + norm.ppf(0.8)) * noise / shift) ** 2)


def plant_test_rows(config: Config) -> list[list[str]]:
    """Expected shift of both outputs by a change of one input, and the readings it takes."""
    static = StaticMap.from_config(config)
    start = np.array([config[n].value for n in ("magnetic_field", "pulp_density", "feed_flow")])
    noise = config["grade_noise_std"].value, config["recovery_noise_std"].value
    rows = []
    for name, change in (
        ("Flow +100 m\u00b3/h", (0, 0, 100)),
        ("Density -50 kg/m\u00b3", (0, -50, 0)),
        ("Density -100 kg/m\u00b3", (0, -100, 0)),
    ):
        shifts = static(start + np.array(change)) - static(start)
        cells = [name]
        for shift, sigma in zip(shifts, noise, strict=True):
            cells += [f"{shift:+.2f}", str(readings_needed(float(shift), sigma))]
        rows.append(cells)
    return rows


def ablation_pairs() -> list[tuple[str, str, str]]:
    """Question, method and the one it is compared with."""
    pairs = []
    for kind, base in FULL.items():
        for question, part, other in (
            ("window against no adaptation", "-window", ""),
            ("filter against window", "-filter", "-window"),
            ("full against filter", "-full", "-filter"),
            ("additive against relative R(k)", "-full-additive", "-full"),
        ):
            pairs.append((f"{question}, {kind}", base + part, base + other))
    for part in ("", "-window", "-filter", "-full", "-full-additive"):
        pairs.append((f"dynamic against static{part}", "kmpc-dynamic" + part, "kmpc-static" + part))
    return pairs


# --- Tables


def tables(results: Results) -> str:
    config = load_config()
    lines = [
        "# Tables of the comparison",
        "",
        "Written by `python -m magsep.report`; do not edit. Definitions are in "
        "[`PROTOCOL.md`](../PROTOCOL.md), the discussion is in [`RESULTS.md`](../RESULTS.md).",
        "",
        f"Code: commit {', '.join(results.commits)}, fingerprint {results.fingerprints[0]}. "
        f"Packages: {'; '.join(results.packages)}.",
        "",
        f"Values are the median [quartiles] over {len(EVALUATION_SEEDS)} seeds.",
        "",
        "## Failed runs",
        "",
    ]
    failures = [
        f"- {kind}, {group}, {method}, {where}: {message}"
        for kind, source in (("run", results.runs), ("tuning", results.tuning))
        for (group, method), part in source.items()
        for where, message in _errors(part)
    ]
    lines += [f"{len(failures)} failures.", "", *failures[:50], ""]

    lines += ["## Methods at the nominal parameters", ""]
    for name, scenario in SCENARIOS.items():
        setup = scenario.setup(name, config, EVALUATION_SEEDS[0])
        lines += [
            f"### {name}",
            "",
            f"65 % Fe is out of reach in {100 * unavoidable_share(setup, scenario.first):.0f} % "
            "of the counted steps.",
            "",
        ]
        rows = []
        for method in (HELD, *METHODS):

            def get(metric: str, method: str = method, name: str = name) -> Array:
                return results.metric(NOMINAL, method, name, metric)

            rows.append(
                [
                    method,
                    spread(get("E")),
                    spread(get("rmse_grade")),
                    spread(get("rmse_recovery")),
                    spread(100 * get("below"), 0),
                    spread(get("largest_grade"), 1),
                    spread(get("largest_recovery"), 1),
                    spread(get("travel_density")),
                    spread(get("travel_flow")),
                    spread(100 * get("overload"), 0),
                ]
            )
        header = ["Method", "E, % Fe", "RMSE grade, % Fe", "RMSE recovery, %"]
        header += ["Below 65 % Fe, % of steps", "Largest error grade", "Largest error recovery"]
        header += ["Travel density", "Travel flow", "Overload, % of steps"]
        lines += table(header, rows)

    lines += ["## Main comparison", ""]
    lines += [
        f"d = E({MAIN_METHOD}) - E(baseline), % Fe; a negative value favours K-MPC. The verdict "
        "uses the wider interval.",
        "",
    ]
    rows = []
    for name in SCENARIOS:
        for baseline in BASELINE_METHODS:
            d = results.difference(NOMINAL, MAIN_METHOD, baseline, name)
            rows.append(
                [name, baseline, f"{np.median(d):+.3f}"]
                + [_interval(d, level) for level in (CONFIDENCE, FAMILY_CONFIDENCE)]
                + [str(results.verdict(NOMINAL, baseline, name))]
            )
    lines += table(["Scenario", "Baseline", "Median d", "95 %", "99 %", "Verdict"], rows)

    lines += ["## S2 without noise: response to the grade steps", ""]
    rows = []
    for method in (HELD, *METHODS):
        cells = [method]
        for step in ("up", "down"):
            time = results.metric(NOMINAL, method, "S2", f"time_{step}")
            reached = time[np.isfinite(time)]
            cells += [
                spread(results.metric(NOMINAL, method, "S2", f"overshoot_{step}"), 0),
                spread(reached, 0) if reached.size else "-",
                f"{np.isinf(time).sum()}/{time.size}",
            ]
        rows.append(cells)
    header = ["Method"]
    for step in ("up", "down"):
        header += [f"Overshoot {step}, %", f"Steps to 95 % {step}, where reached", "Not reached"]
    lines += table(header, rows)

    lines += ["## Filter", ""]
    rows = []
    for method in KERNEL_METHODS:
        if not method.endswith(("filter", "full", "additive")):
            continue
        for name in FILTER_SCENARIOS:
            hits, rejected, outliers = (
                float(np.sum(results.metric(NOMINAL, method, name, count)))
                for count in ("hits", "rejected", "outliers")
            )
            precision = f"{100 * hits / rejected:.0f}" if rejected else "-"
            rows.append([method, name, precision, f"{100 * hits / outliers:.0f}"])
    lines += table(["Method", "Scenario", "Precision, %", "Recall, %"], rows)

    machine = results.timing["machine"]
    lines += [f"## Step time ({machine['processor']}, one thread)", ""]
    times = results.timing["milliseconds"]
    lines += table(
        ["Method", "p50, ms", "p95, ms"],
        ([method, *(f"{t:.2f}" for t in times[method])] for method in METHODS),
    )

    lines += ["## Ablation (exploratory, 95 % intervals)", ""]
    lines += ["Each cell: median d, % Fe, and verdict (B better, W worse, = same, ? open).", ""]
    rows = []
    for question, method, other in ablation_pairs():
        cells = [question]
        for name in SCENARIOS:
            d = results.difference(NOMINAL, method, other, name)
            letter = VERDICT_LETTER[verdict(*median_interval(d, CONFIDENCE))]
            cells.append(f"{np.median(d):+.2f} {letter}")
        rows.append(cells)
    lines += table(["Pair", *SCENARIOS], rows)

    lines += ["## S7: bandwidth", "", "E, % Fe.", ""]
    rows = [
        [method, name]
        + [
            spread(results.metric(f"S7 bandwidth={factor:g}", method, name, "E"))
            for factor in BANDWIDTH_FACTORS
        ]
        for method in BANDWIDTH_METHODS
        for name in BANDWIDTH_SCENARIOS
    ]
    lines += table(["Method", "Scenario", *(f"x {f:g}" for f in BANDWIDTH_FACTORS)], rows)

    lines += ["## Sensitivity: does the verdict hold?", ""]
    rows = []
    found = sensitivity(results)
    for (name, baseline), verdicts in found.items():
        nominal = verdicts[NOMINAL]
        changes = [f"{variant}: {v}" for variant, v in verdicts.items() if v is not nominal]
        rows.append(
            [
                name,
                baseline,
                str(nominal),
                stability(verdicts),
                str(len(verdicts) - 1),
                "; ".join(changes) or "-",
            ]
        )
    header = ["Scenario", "Baseline", "Nominal verdict", "Stability", "Variants"]
    lines += table([*header, "Variants with another verdict"], rows)

    lines += ["## Sensitivity: number of verdicts", ""]
    lines += ["Over all variants and their scenarios, without the nominal runs.", ""]
    rows = []
    for baseline in BASELINE_METHODS:
        counted = [
            v
            for (_, other), verdicts in found.items()
            if other == baseline
            for variant, v in verdicts.items()
            if variant != NOMINAL
        ]
        rows.append([baseline, *(str(counted.count(v)) for v in Verdict), str(len(counted))])
    lines += table(["Baseline", *(str(v) for v in Verdict), "All"], rows)

    lines += ["## Sensitivity: which parameters change the verdicts against PID", ""]
    lines += ["Reversed: better instead of worse, or the other way round.", ""]
    decisive = decisive_variants(results, "pid")
    lines += table(
        ["Variant", "Scenarios", "Another verdict", "Of these reversed"],
        ([name, *map(str, counts)] for name, *counts in decisive if counts[1]),
    )
    unchanged = [name for name, _, changed, _ in decisive if not changed]
    lines += [f"No change: {'; '.join(unchanged) or '-'}.", ""]

    lines += ["## Sensitivity: median d and verdict", ""]
    rows = []
    for variant in (NOMINAL, *VARIANTS):
        for name in results.scenarios(variant):
            cells = [variant, name, spread(results.metric(variant, MAIN_METHOD, name, "E"))]
            for baseline in BASELINE_METHODS:
                d = results.difference(variant, MAIN_METHOD, baseline, name)
                letter = VERDICT_LETTER[results.verdict(variant, baseline, name)]
                cells.append(f"{np.median(d):+.2f} {letter}")
            rows.append(cells)
    lines += table(["Variant", "Scenario", f"E({MAIN_METHOD})", *BASELINE_METHODS], rows)

    lines += ["## Plant test: readings needed", ""]
    lines += [
        "Shift of the steady state in the model, and the number of independent readings before and "
        "after the change that shows it (two-sided 5 %, power 80 %, nominal noise).",
        "",
    ]
    header = ["Change", "Grade, % Fe", "Readings", "Recovery, %", "Readings"]
    lines += table(header, plant_test_rows(config))

    lines += ["## Tuning at the nominal parameters", ""]
    counts = sorted({min(n, TUNING_BUDGET) for n in (1, 20, 40, 60)})
    rows = []
    for method in METHODS:
        part = results.tuning[NOMINAL, method]
        scores = [math.inf if s is None else s for s in part["scores"]]
        rows.append(
            [
                method,
                *(f"{min(scores[:n]):.3f}" for n in counts),
                ", ".join(f"{name} {value:.3g}" for name, value in part["best"].items()),
            ]
        )
    lines += table(["Method", *(f"Best E after {n}" for n in counts), "Chosen"], rows)
    return "\n".join(lines)


def _errors(part: Mapping[str, Any]) -> list[tuple[str, str]]:
    if "scenarios" not in part:
        return [("search", message) for message in part["errors"]]
    return [
        (f"{name}, seed {where}", message)
        for name, scenario in part["scenarios"].items()
        for where, message in scenario["errors"].items()
    ]


def _interval(d: Array, confidence: float) -> str:
    low, high = median_interval(d, confidence)
    return f"[{low:+.3f}, {high:+.3f}]"


def supplement_tables(results: Results, folder: Path) -> str:
    """Amendment 1 of the protocol: E, verdicts, and whether they agree with the nominal ones."""
    extra = {path.stem: json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))}
    origins = [part["provenance"] for part in extra.values()]
    if len({origin["fingerprint"] for origin in origins}) != 1:
        raise ValueError("the supplementary parts come from different code")
    failures = [
        f"- {method}, {where}: {message}"
        for method, part in extra.items()
        for where, message in [*_errors(part), *_errors(part.get("tuning", {"errors": []}))]
    ]

    def metric(method: str, scenario: str, name: str) -> Array:
        column = extra[method]["scenarios"][scenario]["metrics"][name]
        return np.array([math.inf if value is None else value for value in column])

    lines = [
        "## Supplementary variant (amendment 1)",
        "",
        f"Code: commit {', '.join(sorted({o['commit'] for o in origins}))}. "
        f"{len(failures)} failures.",
        "",
        *failures[:50],
        "",
    ]
    scenarios = tuple(extra[MAIN_METHOD]["scenarios"])
    rows = [
        [name, method]
        + [spread(metric(method, name, m)) for m in ("E", "rmse_grade", "rmse_recovery")]
        + [spread(100 * metric(method, name, "below"), 0)]
        for name in scenarios
        for method in (HELD, *COMPARED)
    ]
    header = ["Scenario", "Method", "E, % Fe", "RMSE grade, % Fe", "RMSE recovery, %"]
    lines += table([*header, "Below 65 % Fe, % of steps"], rows)
    rows = []
    for name in scenarios:
        for baseline in BASELINE_METHODS:
            d = paired_differences(metric(MAIN_METHOD, name, "E"), metric(baseline, name, "E"))
            found = verdict(*median_interval(d, FAMILY_CONFIDENCE))
            nominal = results.verdict(NOMINAL, baseline, name)
            row = [name, baseline, f"{np.median(d):+.3f}", _interval(d, FAMILY_CONFIDENCE)]
            row += [str(found), str(nominal), "yes" if found is nominal else "**no**"]
            rows.append(row)
    header = ["Scenario", "Baseline", "Median d", "99 %", "Verdict", "Nominal verdict", "Same"]
    return "\n".join([*lines, *table(header, rows)])


# --- Figures


def _clean(axes: Axes, grid: str = "y") -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#b0b0b0")
    axes.tick_params(colors=MUTED, labelsize=8, length=0)
    axes.grid(axis=grid, color=GRID, linewidth=0.8)  # type: ignore[arg-type]
    axes.set_axisbelow(True)


def _box(
    axes: Axes, x: float, y: float, width: float, height: float, title: str, text: str, color: str
) -> None:
    """A titled box of the scheme; (x, y) is its lower left corner."""
    axes.add_patch(
        matplotlib.patches.FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=1",
            facecolor="white",
            edgecolor=color,
            linewidth=1.4,
        )
    )
    middle = x + width / 2
    axes.text(
        middle,
        y + height - 1.4,
        title,
        ha="center",
        va="top",
        fontsize=9.5,
        color=INK,
        weight="bold",
    )
    axes.text(
        middle,
        y + height - 4.6,
        text,
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
        linespacing=1.3,
    )


def _arrow(axes: Axes, *points: tuple[float, float], color: str = INK) -> None:
    """A line through the points with a head at the last one."""
    for start, end in itertools.pairwise(points[:-1]):
        axes.plot(*zip(start, end, strict=True), color=color, linewidth=1.4)
    axes.annotate(
        "",
        points[-1],
        points[-2],
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "linewidth": 1.4,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def scheme_figure(config: Config) -> Figure:
    """The separator and the loop of K-MPC; the numbers are the nominal parameters."""

    def value(name: str) -> str:
        return f"{config[name].value:g}"

    figure = Figure(figsize=(9.6, 6.4), layout="constrained")
    axes = figure.subplots()
    axes.set(xlim=(0, 96), ylim=(0, 64), aspect="equal")
    axes.axis("off")

    # The drum in section: the pulp flows against the rotation, the concentrate goes with it.
    axes.text(1, 62, "The separator (not to scale)", fontsize=11, color=INK, va="center")
    x, y, radius = 21.0, 48.0, 8.0
    axes.add_patch(
        matplotlib.patches.Wedge((x, y), 11, 180, 360, facecolor="#dcd3c8", edgecolor="none")
    )
    axes.add_patch(
        matplotlib.patches.Circle((x, y), radius, facecolor="white", edgecolor=INK, linewidth=1.6)
    )
    axes.add_patch(
        matplotlib.patches.Wedge(
            (x, y), radius - 0.8, 200, 355, width=2.2, facecolor="#8a8a8a", edgecolor="none"
        )
    )
    angles = np.radians(np.linspace(215, 372, 26))
    axes.plot(
        x + (radius + 0.6) * np.cos(angles),
        y + (radius + 0.6) * np.sin(angles),
        "o",
        color=INK,
        markersize=3,
    )
    axes.text(x, y + 3.2, "drum", ha="center", va="center", fontsize=8.5, color=MUTED)
    axes.text(x, y - 0.4, "fixed magnets", ha="center", va="center", fontsize=8.5, color=MUTED)
    axes.annotate(
        "",
        (x - 4.2, y + 8.8),
        (x + 4.2, y + 8.8),
        arrowprops={
            "arrowstyle": "-|>",
            "color": MUTED,
            "linewidth": 1.2,
            "connectionstyle": "arc3,rad=0.25",
        },
    )
    _arrow(axes, (41, 42), (32, 42))
    axes.text(41.6, 42, "pulp: ore\nand water", va="center", fontsize=8.5, color=INK)
    _arrow(axes, (30.5, 50), (38, 50))
    axes.text(38.6, 50, "concentrate", va="center", fontsize=8.5, color=INK)
    _arrow(axes, (10, 42), (4, 38.5))
    axes.text(1, 36.3, "tailings: waste rock\nand lost iron", va="center", fontsize=8.5, color=INK)

    # The loop.
    axes.text(55, 62, "The control loop", fontsize=11, color=INK, va="center")
    _box(
        axes,
        57,
        43,
        37,
        15,
        "Process",
        f"{value('drums_in_parallel')} drums, field {value('magnetic_field')} T, not adjustable\n"
        f"lag {value('time_constant')} s, dead time {value('dead_time')} s\n"
        "unseen changes: flow, ore, drift",
        INK,
    )
    _box(
        axes,
        68,
        24,
        26,
        12.5,
        "Analyser",
        f"grade, noise \u03c3 {value('grade_noise_std')} % Fe\n"
        f"recovery, noise \u03c3 {value('recovery_noise_std')} %\n"
        "outliers, stuck readings",
        INK,
    )
    _arrow(axes, (81, 43), (81, 36.5))
    axes.add_patch(
        matplotlib.patches.FancyBboxPatch(
            (1, 1),
            94,
            19.5,
            boxstyle="round,pad=0,rounding_size=1.5",
            facecolor="#eef5fd",
            edgecolor=BLUE,
            linewidth=1,
            linestyle="--",
        )
    )
    axes.text(18, 18.2, "K-MPC, once every 60 s", fontsize=9.5, color=INK, va="center")
    _box(
        axes,
        69,
        3,
        24,
        12.5,
        "1  Filter and adapt",
        "rejects bad readings,\nrefits the model\non the good ones",
        BLUE,
    )
    _box(
        axes,
        36,
        3,
        25,
        12.5,
        "2  Predict",
        "kernel model, 10 steps ahead,\ncorrected by the\nlast reading",
        BLUE,
    )
    _box(
        axes,
        3,
        3,
        25,
        12.5,
        "3  Optimize",
        "moves that bring both\noutputs to the setpoint\nwithin the limits",
        BLUE,
    )
    _arrow(axes, (81, 24), (81, 15.5))
    _arrow(axes, (69, 9.2), (61, 9.2), color=BLUE)
    _arrow(axes, (36, 9.2), (28, 9.2), color=BLUE)
    _arrow(axes, (15.5, 15.5), (15.5, 28), (53, 28), (53, 50.5), (57, 50.5))
    axes.text(17, 25.6, "density and flow of the pulp", fontsize=8.5, color=INK, va="center")
    axes.text(
        17, 30.4, "the other methods replace the blue part", fontsize=8.5, color=MUTED, va="center"
    )
    return figure


def curves_figure(config: Config) -> Figure:
    """Static curves through the operating point, by ore, with the range of the assumed shapes."""
    names = ("magnetic_field", "pulp_density", "feed_flow")
    titles = ("Field, T (fixed in the study)", "Pulp density, kg/m\u00b3", "Pulp flow, m\u00b3/h")
    centre = np.array([config[name].value for name in names])
    shapes = [config]
    for name, ends in CURVE_ENDS.items():
        parameter = config[name]
        low, high = ends or (parameter.low, parameter.high)
        shapes += [
            recalibrate(config.with_values(**{name: v})) for v in (low, high) if v is not None
        ]
    maps = [StaticMap.from_config(shape) for shape in shapes]
    noise = [config["grade_noise_std"].value, config["recovery_noise_std"].value]

    figure = Figure(figsize=(9.6, 5.8), layout="constrained")
    axes = figure.subplots(2, 3, sharex="col", sharey="row")
    styles: dict[str, tuple[str, Any]] = {
        "M": (ORANGE, "--"),
        "MX": (BLUE, "-"),
        "Q": ("#6d4bb8", ":"),
    }
    for column, name in enumerate(names):
        low, high = config[name].low, config[name].high
        assert low is not None and high is not None
        inputs = np.tile(centre, (121, 1))
        inputs[:, column] = np.linspace(low, high, 121)
        x = inputs[:, column]
        band = np.array([m(inputs) for m in maps])
        for row in range(2):
            panel = axes[row, column]
            _clean(panel)
            panel.fill_between(
                x, band[..., row].min(0), band[..., row].max(0), color=BLUE, alpha=0.15, linewidth=0
            )
            for ore in ORES if row == 0 else ("MX",):
                color, line = styles[ore]
                output = StaticMap.from_config(config, ore)(inputs)[:, row]
                panel.plot(x, output, line, color=color, linewidth=2)
            point = StaticMap.from_config(config)(centre)[row]
            panel.errorbar(
                centre[column], point, noise[row], fmt="o", color=INK, markersize=5, linewidth=1.2
            )
        requirement = config["grade_requirement"].value
        axes[0, column].axhline(requirement, color=MUTED, linewidth=1, linestyle=(0, (1, 1.5)))
        axes[1, column].set_xlabel(titles[column], fontsize=9, color=MUTED)
    axes[0, 0].set_ylabel("Grade, % Fe", fontsize=9, color=MUTED)
    axes[1, 0].set_ylabel("Recovery, %", fontsize=9, color=MUTED)
    handles: list[Any] = [
        matplotlib.lines.Line2D(
            [], [], color=styles[ore][0], linestyle=styles[ore][1], linewidth=2, label=label
        )
        for ore, label in (("M", "ore M"), ("MX", "ore MX, nominal"), ("Q", "ore Q"))
    ]
    handles += [
        matplotlib.patches.Patch(color=BLUE, alpha=0.15, label="MX, range of the assumed shape"),
        matplotlib.lines.Line2D(
            [],
            [],
            color=INK,
            marker="o",
            linestyle="-",
            linewidth=1.2,
            label="operating point \u00b1 1\u03c3 of one reading",
        ),
        matplotlib.lines.Line2D(
            [], [], color=MUTED, linewidth=1, linestyle=(0, (1, 1.5)), label="required grade"
        ),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False, fontsize=9)
    return figure


def differences_figure(results: Results) -> Figure:
    figure = Figure(figsize=(11, 5.4), layout="constrained")
    axes = figure.subplots(2, 5, sharey=True)
    for panel, name in zip(axes.flat, SCENARIOS, strict=True):
        _clean(panel, "x")
        panel.axvspan(-RELEVANT_DIFFERENCE, RELEVANT_DIFFERENCE, color="#ececec", linewidth=0)
        panel.axvline(0, color=MUTED, linewidth=0.8)
        for row, baseline in enumerate(BASELINE_METHODS):
            d = results.difference(NOMINAL, MAIN_METHOD, baseline, name)
            low, high = median_interval(d, FAMILY_CONFIDENCE)
            panel.plot([low, high], [row, row], color=BLUE, linewidth=2, solid_capstyle="round")
            panel.plot(np.median(d), row, "o", color=BLUE, markersize=7, markeredgecolor="white")
        panel.set_title(name, fontsize=10, color=INK, loc="left")
        panel.set_yticks(range(len(BASELINE_METHODS)), BASELINE_METHODS)
        panel.margins(x=0.12)
    axes[0, 0].invert_yaxis()
    figure.supxlabel(
        f"E({MAIN_METHOD}) - E(baseline), % Fe: median and 99 % interval; left of zero favours "
        "K-MPC, grey is the irrelevant range. Scales differ.",
        fontsize=9,
        color=MUTED,
    )
    return figure


def trajectories_figure(results: Results, name: str) -> Figure:
    """Median output over the seeds, K-MPC against every baseline."""
    scenario = SCENARIOS[name]
    reference = scenario.setup(name, load_config(), EVALUATION_SEEDS[0]).reference
    figure = Figure(figsize=(12, 4.8), layout="constrained")
    axes = figure.subplots(2, len(BASELINE_METHODS), sharex=True, sharey="row")
    ours = np.array(results.runs[NOMINAL, MAIN_METHOD]["scenarios"][name]["bands"]["output"])
    for column, baseline in enumerate(BASELINE_METHODS):
        other = np.array(results.runs[NOMINAL, baseline]["scenarios"][name]["bands"]["output"])
        for row, label in enumerate(("Grade, % Fe", "Recovery, %")):
            panel = axes[row, column]
            _clean(panel)
            steps = np.arange(1, len(reference) + 1)
            panel.step(steps, reference[:, row], color=INK, linewidth=1, linestyle="--")
            for data, color in ((other, ORANGE), (ours, BLUE)):
                panel.fill_between(
                    steps, data[0, :, row], data[2, :, row], color=color, alpha=0.18, linewidth=0
                )
                panel.plot(steps, data[1, :, row], color=color, linewidth=1.6)
            if column == 0:
                panel.set_ylabel(label, fontsize=9, color=MUTED)
        axes[0, column].set_title(baseline, fontsize=10, color=INK, loc="left")
    handles = [
        matplotlib.lines.Line2D([], [], color=BLUE, linewidth=2, label=MAIN_METHOD),
        matplotlib.lines.Line2D([], [], color=ORANGE, linewidth=2, label="baseline of the column"),
        matplotlib.lines.Line2D([], [], color=INK, linewidth=1, linestyle="--", label="setpoint"),
    ]
    figure.legend(handles=handles, loc="outside upper right", ncols=3, frameon=False, fontsize=9)
    figure.supxlabel(
        f"{name}: step (60 s); true output, median and quartiles over the seeds",
        fontsize=9,
        color=MUTED,
    )
    return figure


def sensitivity_figure(results: Results) -> Figure:
    """Verdict of every variant, scenario and baseline."""
    names = ("S2", "S3", "S4-down", "S4-up", "S5-outliers", "S5-rare", "S5-stuck", "ORE")
    found, rows = sensitivity(results), (NOMINAL, *VARIANTS)
    code = {Verdict.BETTER: 0, Verdict.SAME: 1, Verdict.OPEN: 2, Verdict.WORSE: 3}
    colors = ListedColormap([BLUE, "#d4d4d4", "#f5f5f5", RED])
    figure = Figure(figsize=(13, 9.5), layout="constrained")
    axes = figure.subplots(1, len(names), sharey=True)
    for panel, name in zip(axes.flat, names, strict=True):
        grid = np.full((len(rows), len(BASELINE_METHODS)), np.nan)
        for j, baseline in enumerate(BASELINE_METHODS):
            for i, variant in enumerate(rows):
                value = found[name, baseline].get(variant)
                if value is None:
                    continue
                grid[i, j] = code[value]
                ink = "white" if value in (Verdict.BETTER, Verdict.WORSE) else MUTED
                panel.text(
                    j, i, VERDICT_LETTER[value], ha="center", va="center", fontsize=7, color=ink
                )
        panel.imshow(np.ma.masked_invalid(grid), cmap=colors, vmin=0, vmax=3, aspect="auto")
        panel.set_xticks(range(len(BASELINE_METHODS)), BASELINE_METHODS, rotation=90)
        panel.set_xticks(np.arange(-0.5, len(BASELINE_METHODS)), minor=True)
        panel.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        panel.grid(which="minor", color="white", linewidth=2)
        panel.tick_params(which="both", length=0, labelsize=8, colors=MUTED)
        panel.spines[:].set_visible(False)
        panel.set_title(name, fontsize=10, color=INK, loc="left")
    axes[0].set_yticks(range(len(rows)), rows)
    figure.supxlabel(
        f"{MAIN_METHOD} against the baseline: B better, W worse, = no relevant difference, "
        "? inconclusive; blank: not run",
        fontsize=9,
        color=MUTED,
    )
    return figure


def bandwidth_figure(results: Results) -> Figure:
    figure = Figure(figsize=(7.5, 3.2), layout="constrained")
    axes = figure.subplots(1, len(BANDWIDTH_SCENARIOS))
    for panel, name in zip(axes, BANDWIDTH_SCENARIOS, strict=True):
        _clean(panel)
        for method, color in zip(BANDWIDTH_METHODS, (ORANGE, BLUE), strict=True):
            values = np.array(
                [
                    quartiles(results.metric(f"S7 bandwidth={f:g}", method, name, "E"))
                    for f in BANDWIDTH_FACTORS
                ]
            )
            panel.fill_between(
                BANDWIDTH_FACTORS, values[:, 0], values[:, 2], color=color, alpha=0.18, linewidth=0
            )
            panel.plot(BANDWIDTH_FACTORS, values[:, 1], "o-", color=color, label=method)
        panel.set_ylim(bottom=0)
        panel.set_xticks(BANDWIDTH_FACTORS)
        panel.set_title(name, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("E, % Fe", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    figure.supxlabel(
        "Bandwidth / bandwidth from leave-one-out; median and quartiles", fontsize=9, color=MUTED
    )
    return figure


def write(parts: Path) -> None:
    results = Results(parts)
    root = parts.parent
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    text = tables(results)
    if (root / "supplement").is_dir():
        text += "\n" + supplement_tables(results, root / "supplement")
    (root / "TABLES.md").write_text(text)
    config = load_config()
    drawings = {
        "scheme": scheme_figure(config),
        "curves": curves_figure(config),
        "differences": differences_figure(results),
        "sensitivity": sensitivity_figure(results),
        "bandwidth": bandwidth_figure(results),
    }
    for name in SCENARIOS:
        drawings[f"trajectories-{name}"] = trajectories_figure(results, name)
    for name, figure in drawings.items():
        figure.savefig(figures / f"{name}.png", dpi=150, metadata={"Software": ""})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tables and figures from the finished parts")
    parser.add_argument("--parts", type=Path, default=PARTS)
    write(parser.parse_args().parts)
