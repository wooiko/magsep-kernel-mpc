import json
import math
from pathlib import Path

import numpy as np
import pytest

from magsep import load_config
from magsep.config import Config
from magsep.experiment import (
    HELD,
    METRICS,
    NOMINAL,
    STEPS,
    Budget,
    Models,
    Unit,
    evaluate,
    load,
    part_path,
    run_unit,
    save,
    tune_method,
    units,
)
from magsep.identification import Dataset
from magsep.methods import METHODS, Builder, Method, with_bandwidth
from magsep.protocol import SCENARIOS, VARIANTS
from magsep.tuning import Values

CONFIG = load_config()
# Seeds outside those of the protocol, so that no test shows a result of the comparison.
SMALL = Budget(tuning_seeds=(9000,), evaluations=2, seeds=(9001, 9002), scenarios=("S2", "S3"))


def _broken(config: Config, data: Dataset) -> Builder:
    def build(values: Values) -> object:
        raise RuntimeError("no controller")

    return build  # type: ignore[return-value]


BROKEN = Method(METHODS["lmpc"].space, _broken)


def test_units_cover_the_protocol_once() -> None:
    work = units()
    assert len(work) == len(set(work))
    retuned = sum(variant.retune for variant in VARIANTS.values())
    assert len(work) == 1 + len(METHODS) + 6 * retuned
    assert {u.method for u in work if u.tuned_for == NOMINAL} == {HELD, *METHODS}


def test_unit_writes_all_parts_and_continues(tmp_path: Path) -> None:
    unit = Unit(NOMINAL, "lmpc")
    run_unit(unit, tmp_path, SMALL)
    tuning = load(part_path(tmp_path, "tuning", NOMINAL, "lmpc"))
    runs = load(part_path(tmp_path, "runs", NOMINAL, "lmpc"))
    assert tuning is not None and runs is not None
    assert len(tuning["scores"]) == 2
    s2 = runs["scenarios"]["S2"]
    assert set(s2["metrics"]) == {*METRICS, *STEPS}
    assert all(len(column) == 2 for column in s2["metrics"].values())
    assert s2["errors"] == {}
    assert np.shape(s2["bands"]["output"]) == (3, 240, 2)
    files = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*.json")}
    # Variants that keep the nominal tuning and have S2 or S3: the four unknown to the methods.
    assert len(list((tmp_path / "runs").iterdir())) == 1 + sum(
        not variant.retune for variant in VARIANTS.values()
    )
    lost = part_path(tmp_path, "runs", NOMINAL, "lmpc")
    lost.unlink()
    run_unit(unit, tmp_path, SMALL)
    again = load(lost)
    assert again is not None and again["scenarios"] == runs["scenarios"]
    assert all(p.stat().st_mtime_ns == t for p, t in files.items() if p != lost)


def test_retuned_and_held_units(tmp_path: Path) -> None:
    name = "grade_density_curvature=5e-05"
    run_unit(Unit(name, "pid"), tmp_path, SMALL)
    runs = load(part_path(tmp_path, "runs", name, "pid"))
    assert runs is not None and set(runs["scenarios"]) == {"S3"}  # S2 cannot be built
    run_unit(Unit(NOMINAL, HELD), tmp_path, SMALL)
    held = load(part_path(tmp_path, "runs", NOMINAL, HELD))
    assert held is not None
    assert held["scenarios"]["S3"]["metrics"]["travel_flow"] == [0, 0]


def test_parts_of_other_code_are_not_used(tmp_path: Path) -> None:
    path = tmp_path / "part.json"
    save(path, {"provenance": {"fingerprint": "other"}, "x": math.inf})
    assert json.loads(path.read_text())["x"] is None
    assert load(path) is None
    assert load(tmp_path / "absent.json") is None


def test_failed_runs_stay_in_the_sample() -> None:
    found = evaluate(Models(BROKEN, CONFIG), {}, CONFIG, ["S3"], (9001, 9002))["S3"]
    assert found["metrics"]["E"] == [math.inf, math.inf]
    assert len(found["errors"]) == 2 and "no controller" in str(found["errors"])
    tuning = tune_method(BROKEN, CONFIG, SMALL)
    assert tuning["scores"] == (math.inf, math.inf)
    assert tuning["best"] == pytest.approx(BROKEN.defaults())


@pytest.mark.parametrize("name", ["kmpc-dynamic", "kmpc-dynamic-full"])
def test_bandwidth_factor(name: str) -> None:
    def errors(method: Method) -> list[float]:
        models = Models(method, CONFIG)
        found = evaluate(models, method.defaults(), CONFIG, ["S3"], (9001,))
        errors: list[float] = found["S3"]["metrics"]["E"]
        return errors

    nominal = errors(METHODS[name])
    assert errors(with_bandwidth(name, 1.0)) == nominal
    assert errors(with_bandwidth(name, 0.7)) != nominal


def test_filter_counts_only_where_there_are_outliers() -> None:
    method = METHODS["kmpc-static-filter"]
    models = Models(method, CONFIG)
    found = evaluate(models, method.defaults(), CONFIG, ["S5-rare"], (9001,))["S5-rare"]
    counts = found["metrics"]
    assert 0 < counts["hits"][0] <= min(counts["rejected"][0], counts["outliers"][0])
    assert counts["outliers"][0] in (11, 12)  # the last reading is never judged
    assert "hits" not in evaluate(None, {}, CONFIG, ["S1"], (9001,))["S1"]["metrics"]
    assert set(SCENARIOS) >= {"S1", "S5-rare"}
