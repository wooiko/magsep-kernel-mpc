import numpy as np
import pytest

from magsep.krr import KernelRidge, Scaler, select

RNG = np.random.default_rng(0)
LOW, HIGH = np.array([1240.0, 200.0]), np.array([1530.0, 600.0])
INPUTS = RNG.uniform(LOW, HIGH, (40, 2))
OUTPUTS = np.stack(
    [
        66 - 1.8e-4 * (INPUTS[:, 0] - 1400) ** 2 + RNG.normal(0, 0.5, 40),
        100 - 0.05 * INPUTS[:, 1] + RNG.normal(0, 2.0, 40),
    ],
    axis=1,
)
RIDGE = np.array([0.3, 0.02])


def reference(
    train_z: np.ndarray, y: np.ndarray, z: np.ndarray, width: float, ridge: float
) -> float:
    """Prediction written out with loops, independent of the implementation."""

    def k(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.exp(-np.sum((a - b) ** 2) / (2 * width**2)))

    gram = np.array([[k(a, b) for b in train_z] for a in train_z])
    alpha = np.linalg.solve(gram + ridge * np.eye(len(y)), y)
    return float(sum(c * k(a, z) for c, a in zip(alpha, train_z, strict=True)))


def brute_force_loo(width: float, ridge: float, output: int) -> np.ndarray:
    """Refit without each sample; the normalization stays that of the whole set."""
    z = Scaler.fit(INPUTS).normalize(INPUTS)
    scaler = Scaler.fit(OUTPUTS)
    y = scaler.normalize(OUTPUTS)[:, output]
    errors = [
        y[i] - reference(np.delete(z, i, 0), np.delete(y, i), z[i], width, ridge)
        for i in range(len(y))
    ]
    return np.asarray(np.array(errors) * scaler.scale[output])


@pytest.mark.parametrize("width", [0.1, 0.8, 5.0])
@pytest.mark.parametrize("ridge", [1e-4, 1.0])
def test_loo_matches_refitting(width: float, ridge: float) -> None:
    model = KernelRidge.fit(INPUTS, OUTPUTS, width, ridge)
    for j in range(2):
        assert model.loo_errors[:, j] == pytest.approx(brute_force_loo(width, ridge, j), rel=1e-6)


def test_loo_matches_the_hat_matrix_formula() -> None:
    model = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    z = model.centers
    gram = np.exp(-((z[:, None] - z) ** 2).sum(-1) / (2 * 0.8**2))
    for j, ridge in enumerate(RIDGE):
        hat = gram @ np.linalg.inv(gram + ridge * np.eye(40))
        residual = OUTPUTS[:, j] - model.predict(INPUTS)[:, j]
        assert model.loo_errors[:, j] == pytest.approx(residual / (1 - np.diag(hat)))


def test_prediction_matches_the_definition() -> None:
    model = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    point = np.array([1390.0, 420.0])
    scaler = Scaler.fit(OUTPUTS)
    y = scaler.normalize(OUTPUTS)
    z = (point - INPUTS.mean(axis=0)) / INPUTS.std(axis=0)
    expected = [reference(model.centers, y[:, j], z, 0.8, RIDGE[j]) for j in range(2)]
    assert model.predict(point) == pytest.approx(scaler.mean + scaler.scale * np.array(expected))


@pytest.mark.parametrize("width", [0.3, 1.0, 5.0])
def test_jacobian_matches_central_differences(width: float) -> None:
    model = KernelRidge.fit(INPUTS, OUTPUTS, width, RIDGE)
    points = np.random.default_rng(1).uniform(LOW, HIGH, (20, 2))
    numeric = np.empty((20, 2, 2))
    for d, step in enumerate(1e-4 * (HIGH - LOW)):
        h = step * np.eye(2)[d]
        numeric[..., d] = (model.predict(points + h) - model.predict(points - h)) / (2 * step)
    jacobian = model.jacobian(points)
    for d in range(2):
        size = np.abs(jacobian[..., d]).max(axis=0)
        assert np.all(np.abs(jacobian - numeric)[..., d] < 1e-5 * size)


def test_single_point_and_batch_agree() -> None:
    model = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    points = INPUTS[:6].reshape(2, 3, 2)
    assert model.predict(points).shape == (2, 3, 2)
    assert model.jacobian(points).shape == (2, 3, 2, 2)
    assert model.predict(points)[1, 2] == pytest.approx(model.predict(points[1, 2]))
    assert model.jacobian(points)[1, 2] == pytest.approx(model.jacobian(points[1, 2]))


def test_outputs_are_fitted_independently() -> None:
    both = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    for j in range(2):
        alone = KernelRidge.fit(INPUTS, OUTPUTS[:, [j]], 0.8, RIDGE[j])
        assert alone.predict(INPUTS)[:, 0] == pytest.approx(both.predict(INPUTS)[:, j])


def test_constant_input_is_ignored_but_must_keep_its_value() -> None:
    fixed = np.column_stack([np.full(40, 0.154), INPUTS])
    model = KernelRidge.fit(fixed, OUTPUTS, 0.8, RIDGE)
    plain = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    assert model.predict(fixed) == pytest.approx(plain.predict(INPUTS))
    jacobian = model.jacobian(fixed[0])
    assert np.all(jacobian[:, 0] == 0)
    assert jacobian[:, 1:] == pytest.approx(plain.jacobian(INPUTS[0]))
    with pytest.raises(ValueError, match="constant in the training data"):
        model.predict([0.16, 1400.0, 400.0])


def test_selection_is_the_best_of_the_grid() -> None:
    widths, ridges = np.geomspace(0.3, 3.0, 4), np.geomspace(1e-3, 1.0, 5)
    chosen = select(INPUTS, OUTPUTS, widths, ridges)
    variance = OUTPUTS.var(axis=0)
    mse = np.array(
        [
            [
                (KernelRidge.fit(INPUTS, OUTPUTS, w, r).loo_errors ** 2).mean(axis=0) / variance
                for r in ridges
            ]
            for w in widths
        ]
    )
    assert chosen.loo_mse == pytest.approx(mse)
    i = int(np.argmin(mse.min(axis=1).sum(axis=1)))
    assert chosen.bandwidth == widths[i]
    assert np.array_equal(chosen.ridge, ridges[mse[i].argmin(axis=0)])


def test_selection_reports_the_grid_edge() -> None:
    assert select(INPUTS, OUTPUTS, [0.8], [0.1]).at_edge
    assert select(INPUTS, OUTPUTS, [0.01, 0.02], [1e-3, 0.1, 10.0]).at_edge


def test_misuse_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        KernelRidge.fit(INPUTS, OUTPUTS, 0.0, RIDGE)
    with pytest.raises(ValueError, match="positive"):
        select(INPUTS, OUTPUTS, [1.0], [0.0])
    with pytest.raises(ValueError, match="expected inputs"):
        KernelRidge.fit(INPUTS, OUTPUTS[:-1], 1.0, RIDGE)
    with pytest.raises(ValueError, match="finite"):
        KernelRidge.fit(INPUTS, np.where(OUTPUTS > 66, np.nan, OUTPUTS), 1.0, RIDGE)
    with pytest.raises(ValueError, match="output is constant"):
        KernelRidge.fit(INPUTS, np.ones((40, 1)), 1.0, 0.1)
    with pytest.raises(ValueError, match="last axis"):
        KernelRidge.fit(INPUTS, OUTPUTS, 1.0, RIDGE).predict([1.0, 2.0, 3.0])


def test_variance_matches_sequential_conditioning() -> None:
    """Condition the prior on the noisy samples one by one, which needs no matrix inverse."""
    model = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    point = np.array([1300.0, 250.0])
    z = np.vstack([model.centers, model.input_scaler.normalize(point)])
    prior = np.exp(-((z[:, None] - z) ** 2).sum(-1) / (2 * 0.8**2))
    for j, ridge in enumerate(RIDGE):
        covariance = prior.copy()
        for i in range(40):
            column = covariance[:, i].copy()
            covariance -= np.outer(column, column) / (column[i] + ridge)
        assert model.variance(point)[j] == pytest.approx(covariance[-1, -1], rel=1e-6)


def test_variance_is_the_prior_far_away_and_small_at_the_data() -> None:
    model = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    assert model.variance([5000.0, 5000.0]) == pytest.approx([1, 1])
    # A sample alone leaves ridge / (1 + ridge); the others can only lower it.
    assert np.all(model.variance(INPUTS) <= RIDGE / (1 + RIDGE) + 1e-9)


def test_variance_in_units_of_the_ridge_is_largest_for_the_smallest_ridge() -> None:
    points = np.random.default_rng(2).uniform(LOW - 300, HIGH + 300, (50, 2))
    ratios = [
        KernelRidge.fit(INPUTS, OUTPUTS, 1.5, ridge).variance(points)[:, 0] / ridge
        for ridge in (1e-3, 1e-2, 0.1, 1.0)
    ]
    assert np.all(np.diff(ratios, axis=0) <= 0)


def test_given_scalers_are_kept_and_give_the_same_model() -> None:
    first = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE)
    scalers = (first.input_scaler, first.output_scaler)
    again = KernelRidge.fit(INPUTS, OUTPUTS, 0.8, RIDGE, scalers=scalers)
    assert np.array_equal(again.predict(INPUTS), first.predict(INPUTS))
    part = KernelRidge.fit(INPUTS[:10], OUTPUTS[:10], 0.8, RIDGE, scalers=scalers)
    assert (part.input_scaler, part.output_scaler) == scalers
    assert np.array_equal(part.centers, first.centers[:10])
