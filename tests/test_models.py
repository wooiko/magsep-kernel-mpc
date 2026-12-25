from collections.abc import Callable

import numpy as np
import pytest

from magsep.config import load_config
from magsep.identification import TRAINING_SAMPLES, Dataset, rmse, steady_state_data
from magsep.models import (
    HIDDEN_UNITS,
    WEIGHT_DECAYS,
    Affine,
    GreyBox,
    Neural,
    identify_neural,
)
from magsep.statics import Array, StaticMap

CONFIG = load_config()
FIELD = 0.154
LOW, HIGH = np.array([FIELD, 1240.0, 200.0]), np.array([FIELD, 1530.0, 600.0])
DATA = steady_state_data(CONFIG, 1)
TRAINING = DATA[:TRAINING_SAMPLES]
POINTS = np.random.default_rng(0).uniform(LOW, HIGH, (20, 3))

Model = Affine | GreyBox | Neural
FITS: dict[str, Callable[[Dataset], Model]] = {
    "affine": Affine.fit,
    "grey_box": GreyBox.fit,
    "neural": lambda data: Neural.fit(data, 8, 1.0),
}


@pytest.fixture(scope="module", params=list(FITS))
def model(request: pytest.FixtureRequest) -> Model:
    return FITS[request.param](TRAINING)


def test_jacobian_matches_central_differences(model: Model) -> None:
    jacobian = model.jacobian(POINTS)
    for d in (1, 2):
        step = 1e-5 * (HIGH[d] - LOW[d])
        h = step * np.eye(3)[d]
        numeric = (model.predict(POINTS + h) - model.predict(POINTS - h)) / (2 * step)
        size = np.abs(jacobian[..., d]).max(axis=0)
        assert np.all(np.abs(jacobian[..., d] - numeric) <= 1e-5 * size + 1e-9)
    assert np.all(jacobian[..., 0] == 0)


def test_single_point_and_batch_agree(model: Model) -> None:
    assert model.predict(POINTS).shape == (20, 2)
    assert model.jacobian(POINTS).shape == (20, 2, 3)
    assert model.predict(POINTS[3]).shape == (2,)
    assert model.jacobian(POINTS[3]).shape == (2, 3)
    assert model.predict(POINTS[3]) == pytest.approx(model.predict(POINTS)[3])
    assert model.jacobian(POINTS[3]) == pytest.approx(model.jacobian(POINTS)[3])


@pytest.mark.parametrize("method", ["predict", "jacobian"])
def test_other_induction_is_rejected(model: Model, method: str) -> None:
    with pytest.raises(ValueError, match="constant in the training data"):
        getattr(model, method)([0.16, 1400.0, 400.0])


@pytest.mark.parametrize("field", [(FIELD, FIELD), (0.1, 0.2)])
def test_affine_recovers_an_affine_process(field: tuple[float, float]) -> None:
    rng = np.random.default_rng(2)
    low, high = np.array([field[0], 1240.0, 200.0]), np.array([field[1], 1530.0, 600.0])
    inputs = rng.uniform(low, high, (30, 3))
    gain = np.array([[40.0, -0.01, -0.005], [90.0, 0.02, -0.04]])
    if field[0] == field[1]:
        gain[:, 0] = 0

    def process(u: Array) -> Array:
        return np.asarray(np.array([50.0, 60.0]) + u @ gain.T)

    outputs = process(inputs)
    model = Affine.fit(Dataset(inputs, outputs, outputs))
    points = rng.uniform(low, high, (10, 3))
    assert model.predict(points) == pytest.approx(process(points))
    assert model.jacobian(points[0]) == pytest.approx(gain)


def test_grey_box_reproduces_the_static_map() -> None:
    model = GreyBox.fit(Dataset(TRAINING.inputs, TRAINING.clean, TRAINING.clean))
    axes = np.linspace(LOW[1], HIGH[1], 30), np.linspace(LOW[2], HIGH[2], 30)
    density, flow = np.meshgrid(*axes)
    grid = np.stack([np.full_like(density, FIELD), density, flow], axis=-1)
    assert np.abs(model.predict(grid) - StaticMap.from_config(CONFIG)(grid)).max() < 1e-4


def test_grey_box_needs_constant_induction() -> None:
    inputs = TRAINING.inputs.copy()
    inputs[:, 0] = np.linspace(0.1, 0.2, len(TRAINING))
    with pytest.raises(ValueError, match="constant induction"):
        GreyBox.fit(Dataset(inputs, TRAINING.measured, TRAINING.clean))


def test_neural_is_reproducible_with_the_same_seed() -> None:
    first, again = (Neural.fit(TRAINING, 4, 1.0, seed=3) for _ in range(2))
    assert np.array_equal(first.predict(POINTS), again.predict(POINTS))


def test_neural_prediction_matches_the_formula() -> None:
    model = Neural.fit(TRAINING, 8, 1.0)
    # The induction is constant in the data, so it is normalized to zero.
    z = np.zeros_like(POINTS)
    mean, std = TRAINING.inputs.mean(axis=0), TRAINING.inputs.std(axis=0)
    z[:, 1:] = (POINTS[:, 1:] - mean[1:]) / std[1:]
    hidden = np.tanh(z @ model.hidden_weights + model.hidden_bias)
    normalized = hidden @ model.output_weights + model.output_bias
    expected = TRAINING.measured.mean(axis=0) + TRAINING.measured.std(axis=0) * normalized
    assert model.predict(POINTS) == pytest.approx(expected)


def test_identified_neural_network_is_accurate() -> None:
    model, units, decay = identify_neural(TRAINING)
    test = DATA[TRAINING_SAMPLES:]
    assert len(test) == 100
    assert units in HIDDEN_UNITS
    assert decay in WEIGHT_DECAYS
    assert model.hidden_bias.shape == (units,)
    assert np.all(rmse(model.predict(test.inputs) - test.clean) < 0.3 * test.clean.std(axis=0))
