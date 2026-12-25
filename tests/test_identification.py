import numpy as np
import pytest

from magsep import StaticMap, load_config
from magsep.identification import (
    TRAINING_SAMPLES,
    identify,
    rmse,
    steady_state_data,
    true_jacobian,
)
from magsep.process import input_range

CONFIG = load_config()
QUIET = CONFIG.with_values(grade_noise_std=0.7, recovery_noise_std=0.5, noise_correlation=0.0)


def test_data_cover_the_range_and_carry_the_configured_noise() -> None:
    data = steady_state_data(CONFIG, 1, samples=20_000)
    low, high = input_range(CONFIG)
    assert np.all(data.inputs[:, 0] == CONFIG["magnetic_field"].value)
    assert data.inputs[:, 1:].min(axis=0) == pytest.approx(low[1:], rel=1e-2)
    assert data.inputs[:, 1:].max(axis=0) == pytest.approx(high[1:], rel=1e-2)
    assert data.clean == pytest.approx(StaticMap.from_config(CONFIG)(data.inputs))
    noise: np.ndarray = data.measured - data.clean
    assert noise.std(axis=0) == pytest.approx([1.5, 4.2], rel=0.03)
    assert np.corrcoef(noise.T)[0, 1] == pytest.approx(-0.55, abs=0.03)


def test_data_depend_only_on_the_seed() -> None:
    a, b, c = (steady_state_data(CONFIG, seed, samples=5) for seed in (1, 1, 2))
    assert np.array_equal(a.measured, b.measured)
    assert not np.array_equal(a.measured, c.measured)


def test_induction_varies_only_in_the_three_input_option() -> None:
    config = CONFIG.with_values(field_move_limit=0.005)
    field = steady_state_data(config, 1).inputs[:, 0]
    assert field.min() < 0.085 and field.max() > 0.175


def test_model_is_closer_to_the_truth_than_a_measurement() -> None:
    data = steady_state_data(CONFIG, 1)
    model, _ = identify(data[:TRAINING_SAMPLES])
    test = data[TRAINING_SAMPLES:]
    error = rmse(model.predict(test.inputs) - test.clean)
    assert np.all(error < 0.5 * rmse(test.measured - test.clean))
    assert np.all(error < 0.5 * test.clean.std(axis=0))


def test_model_recovers_the_true_slopes_when_noise_is_low() -> None:
    model, _ = identify(steady_state_data(QUIET, 1, samples=TRAINING_SAMPLES))
    point = np.array([0.154, 1350.0, 400.0])
    truth, slope = true_jacobian(CONFIG, point), model.jacobian(point)
    assert slope[0, 1] == pytest.approx(truth[0, 1], rel=0.2)
    assert slope[1, 2] == pytest.approx(truth[1, 2], rel=0.2)
