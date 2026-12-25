from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from magsep import StaticMap, load_config
from magsep.experiment import Budget
from magsep.process import Disturbances, Process
from magsep.protocol import S2_GRADES, SCENARIOS, TUNING_RUNS
from magsep.protocol import common_recovery as nominal_common_recovery
from magsep_supplement.process import (
    CoupledMap,
    CoupledProcess,
    Coupling,
    common_recovery,
    coupled_setup,
    coupled_training,
)
from magsep_supplement.run import run_method

CONFIG = load_config()
COUPLING = Coupling.load()
NO_TERM = replace(COUPLING, interaction=0.0)
START = np.array([0.154, 1400.0, 400.0])
MAP = CoupledMap(StaticMap.from_config(CONFIG), COUPLING.interaction)


def test_nominal_process_at_constant_nominal_flow() -> None:
    faults = Disturbances.none(60).with_sensor_faults(
        CONFIG, np.random.default_rng(1), outliers=5, stuck_episodes=2
    )
    faults = faults.with_linear_drift(2.0, 3.0)
    one, two = Process(CONFIG, faults, 9000), CoupledProcess(CONFIG, NO_TERM, faults, 9000)
    np.testing.assert_allclose(one.initial.measured, two.initial.measured)
    for density in 1400 + 80 * np.sin(np.arange(60)):
        a, b = (p.step([0.154, density, 400.0]) for p in (one, two))
        for name in ("applied", "output", "clean", "measured"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-9)


@pytest.mark.parametrize(("flow", "delay"), [(200.0, 180.0), (400.0, 120.0), (600.0, 100.0)])
def test_dead_time_at_constant_flow(flow: float, delay: float) -> None:
    # Density is moved at the start of step 0; the flow is constant from the beginning.
    process = CoupledProcess(CONFIG, COUPLING, Disturbances.none(12), 9000, [0.154, 1300.0, flow])
    before = process.initial.clean
    target = MAP([0.154, 1320.0, flow])
    for k in range(12):
        clean = process.step([0.154, 1320.0, flow]).clean
        passed = max(0.0, 60.0 * (k + 1) - delay)
        expected = target + (before - target) * np.exp(-passed / 120.0)
        np.testing.assert_allclose(clean, expected, atol=1e-9)


def test_line_volume_is_kept_while_the_flow_changes() -> None:
    disturbances = Disturbances.none(6).with_flow_step(2, 100.0)
    process = CoupledProcess(CONFIG, COUPLING, disturbances, 9000)
    for _ in range(6):
        process.step(START)
    # At 150 s: 30 s at 500 m^3/h moved 15000, the other 9000 of 24000 took 22.5 s at 400.
    assert process._entry_time(150.0) == pytest.approx(120 - 22.5)


def test_interaction_moves_the_best_density() -> None:
    density = np.linspace(1240, 1530, 2901)
    for flow in (200.0, 600.0):
        inputs = np.column_stack([np.full(2901, 0.154), density, np.full(2901, flow)])
        best = density[np.argmax(MAP(inputs)[:, 0])]
        assert best == pytest.approx(float(MAP.optimal_density(flow)), abs=0.1)
    assert MAP.optimal_density(600.0) == pytest.approx(1400 - 0.02 / 3.6e-4)
    np.testing.assert_allclose(MAP(START), StaticMap.from_config(CONFIG)(START))


def test_setpoints() -> None:
    assert common_recovery(CONFIG, NO_TERM) == pytest.approx(
        nominal_common_recovery(CONFIG, S2_GRADES), abs=1e-9
    )
    s3 = coupled_setup(SCENARIOS["S3"], "S3", CONFIG, COUPLING, 9000)
    np.testing.assert_array_equal(s3.reference, s3.base.reference)
    tuning = coupled_setup(TUNING_RUNS["T-setpoint"], "T-setpoint", CONFIG, COUPLING, 9000)
    np.testing.assert_allclose(tuning.reference[100], MAP([0.154, 1340.0, 450.0]))
    np.testing.assert_allclose(tuning.reference[0], MAP(START))


def test_training_data_come_from_the_coupled_map() -> None:
    data = coupled_training(SCENARIOS["S2"], CONFIG, COUPLING, 9000)
    np.testing.assert_allclose(data.clean, MAP(data.inputs))


def test_run_is_stored(tmp_path: Path) -> None:
    budget = Budget(tuning_seeds=(9000,), evaluations=2, seeds=(9001,))
    run_method("lmpc", tmp_path, budget)
    assert run_method("lmpc", tmp_path, budget) == "lmpc: ready"
    run_method("held", tmp_path, budget)
