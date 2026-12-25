import math
from pathlib import Path

import numpy as np
import pytest

from magsep import load_config
from magsep.experiment import (
    COMPARED,
    COUNTS,
    HELD,
    METRICS,
    NOMINAL,
    STEPS,
    part_path,
    save,
)
from magsep.methods import METHODS
from magsep.protocol import (
    BANDWIDTH_FACTORS,
    EVALUATION_SEEDS,
    MAIN_METHOD,
    SCENARIOS,
    VARIANTS,
    Verdict,
    applicable,
)
from magsep.report import (
    Results,
    ablation_pairs,
    decisive_variants,
    quartiles,
    readings_needed,
    sensitivity,
    stability,
    write,
)

ORIGIN = {"fingerprint": "f", "commit": "c", "packages": {"numpy": "2"}}
LENGTHS = {name: len(s.setup(name, load_config(), 9000).reference) for name, s in SCENARIOS.items()}


def fake_parts(root: Path) -> None:
    """Invented numbers in the format of the runner: K-MPC has 1, the others 2, in S3 equal."""
    rng = np.random.default_rng(0)

    def runs(group: str, method: str, names: tuple[str, ...]) -> None:
        scenarios = {}
        for name in names:
            level = 1.0 if method == MAIN_METHOD or name == "S3" else 2.0
            columns = {
                metric: (level + 1e-3 * rng.random(len(EVALUATION_SEEDS))).tolist()
                for metric in (*METRICS, *STEPS, *COUNTS)
            }
            scenarios[name] = {"metrics": columns, "errors": {}}
            if group == NOMINAL:
                output = np.full((3, LENGTHS[name], 2), level).tolist()
                scenarios[name]["bands"] = {"output": output}
        content = {"provenance": ORIGIN, "scenarios": scenarios}
        save(part_path(root, "runs", group, method), content)

    for method in (HELD, *METHODS):
        runs(NOMINAL, method, tuple(SCENARIOS))
    for method in METHODS:
        tuning = {"best": {"gain": 1.0}, "scores": [math.inf, 2.0], "errors": ["bad values"]}
        save(part_path(root, "tuning", NOMINAL, method), {"provenance": ORIGIN, **tuning})
    for method in ("kmpc-dynamic", MAIN_METHOD):
        for factor in BANDWIDTH_FACTORS:
            runs(f"S7 bandwidth={factor:g}", method, ("S2", "S3"))
    for name, variant in VARIANTS.items():
        for method in COMPARED:
            runs(name, method, applicable(variant, load_config()))
    times = {method: [1.0, 2.0] for method in METHODS}
    machine = {"processor": "test", "cores": 1}
    save(
        root / "timing.json",
        {"provenance": ORIGIN, "machine": machine, "milliseconds": times},
    )


def test_report_from_invented_parts(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    fake_parts(parts)
    for method in (HELD, *COMPARED):
        part = Results(parts).runs[NOMINAL, method]
        names = {name: part["scenarios"][name] for name in ("S2", "S3")}
        save(tmp_path / "supplement" / f"{method}.json", {**part, "scenarios": names})
    write(parts)
    text = (tmp_path / "TABLES.md").read_text()
    assert "| S1 | pid | -1.000 |" in text and "bad values" in text
    assert "| S2 | pid | -1.000 |" in text.split("Supplementary variant")[1]
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5 + len(SCENARIOS)
    found = sensitivity(Results(parts))
    assert found["S2", "pid"][NOMINAL] is Verdict.BETTER
    assert set(found["S3", "nmpc"].values()) == {Verdict.SAME}
    assert "drift opposite" in found["S4-down", "pid"]
    assert set(found["S1", "pid"]) == {NOMINAL}
    assert {changed for _, _, changed, _ in decisive_variants(Results(parts), "pid")} == {0}


def test_parts_of_different_code_are_refused(tmp_path: Path) -> None:
    fake_parts(tmp_path)
    save(tmp_path / "runs" / "x" / "pid.json", {"provenance": {**ORIGIN, "fingerprint": "g"}})
    with pytest.raises(ValueError, match="different code"):
        Results(tmp_path)


def test_stability() -> None:
    b, w, s = Verdict.BETTER, Verdict.WORSE, Verdict.SAME
    assert stability({NOMINAL: b}) == "nominal only"
    assert stability({NOMINAL: b, "a": b}) == "robust"
    assert stability({NOMINAL: b, "a": s}) == "dependent"
    assert stability({NOMINAL: b, "a": s, "b": w}) == "reversed"
    assert stability({NOMINAL: s, "a": b, "b": w}) == "dependent"


def test_ablation_pairs_are_methods() -> None:
    pairs = ablation_pairs()
    assert len(pairs) == 13
    assert {name for _, *names in pairs for name in names} <= set(METHODS)


def test_quartiles_with_failed_runs() -> None:
    assert quartiles(np.arange(5.0)) == (1, 2, 3)
    assert quartiles(np.array([1.0, 2.0, math.inf, math.inf])) == (2, math.inf, math.inf)


def test_readings_needed() -> None:
    # 2 * (1.95996 + 0.84162)^2 = 15.698 for a shift of one sigma
    assert readings_needed(1.0, 1.0) == 16
    assert readings_needed(-0.5, 1.0) == 63
