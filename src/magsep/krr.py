"""Kernel ridge regression with an RBF kernel: fit, leave-one-out errors, Jacobian.

Inputs and outputs are normalized to zero mean and unit variance. All outputs share the
Gram matrix K, so also the bandwidth; each output has its own ridge::

    k(z, z') = exp(-|z - z'|^2 / (2 bandwidth^2)),  alpha = (K + ridge I)^-1 y

The same K gives the variance of a Gaussian process with this kernel and noise variance ridge.

Design choices are explained in IDENTIFICATION.md.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from magsep.statics import Array


@dataclass(frozen=True, slots=True, eq=False)
class Scaler:
    """Normalization to zero mean and unit variance, column by column.

    A constant column gets an infinite scale: it is always normalized to zero, and
    derivatives with respect to it are zero.
    """

    mean: Array
    scale: Array

    @classmethod
    def fit(cls, data: Array) -> Self:
        constant = np.ptp(data, axis=0) == 0
        # The mean of equal numbers can differ from them by rounding.
        mean = np.where(constant, data[0], data.mean(axis=0))
        return cls(mean, np.where(constant, np.inf, data.std(axis=0)))

    def normalize(self, data: Array) -> Array:
        return np.asarray((data - self.mean) / self.scale)

    def normalize_inputs(self, inputs: ArrayLike) -> Array:
        """Normalize model inputs (..., d); an input constant in the data must keep its value."""
        u = np.asarray(inputs, dtype=np.float64)
        d = self.mean.size
        if u.ndim == 0 or u.shape[-1] != d:
            raise ValueError(f"expected {d} inputs along the last axis, got shape {u.shape}")
        fixed = np.isinf(self.scale)
        if not np.allclose(u[..., fixed], self.mean[fixed], rtol=1e-9, atol=0):
            raise ValueError("an input that was constant in the training data has another value")
        return self.normalize(u)


@dataclass(frozen=True, slots=True, eq=False)
class KernelRidge:
    """Fitted model of m outputs over d inputs."""

    bandwidth: float  # in units of the normalized inputs
    ridge: Array  # one per output, shape (m,)
    centers: Array  # normalized training inputs, shape (n, d)
    coefficients: Array  # alpha, shape (n, m)
    input_scaler: Scaler
    output_scaler: Scaler
    loo_errors: Array  # leave-one-out errors in output units, shape (n, m)
    inverses: Array  # (K + ridge I)^-1, shape (m, n, n)

    @classmethod
    def fit(
        cls,
        inputs: ArrayLike,
        outputs: ArrayLike,
        bandwidth: float,
        ridge: ArrayLike,
        *,
        scalers: tuple[Scaler, Scaler] | None = None,
    ) -> Self:
        """Fit to inputs (n, d) and outputs (n, m); ``ridge`` is a scalar or one per output.

        ``scalers`` for inputs and outputs replace the normalization by the data, so that
        bandwidth and ridge keep their meaning when a model is fitted again to other data.
        """
        u, y = _training_data(inputs, outputs)
        ridges = np.broadcast_to(np.asarray(ridge, dtype=np.float64), y.shape[1:]).copy()
        _check_positive(np.append(ridges, bandwidth))
        input_scaler, output_scaler = scalers or (Scaler.fit(u), _output_scaler(y))
        z = input_scaler.normalize(u)
        alpha, loo, inverses = _solve(_kernel(z, z, bandwidth), output_scaler.normalize(y), ridges)
        return cls(
            bandwidth=float(bandwidth),
            ridge=ridges,
            centers=z,
            coefficients=alpha,
            input_scaler=input_scaler,
            output_scaler=output_scaler,
            loo_errors=loo * output_scaler.scale,
            inverses=inverses,
        )

    def predict(self, inputs: ArrayLike) -> Array:
        """Outputs (..., m) for inputs (..., d)."""
        k = _kernel(self.input_scaler.normalize_inputs(inputs), self.centers, self.bandwidth)
        return np.asarray(
            self.output_scaler.mean + self.output_scaler.scale * (k @ self.coefficients)
        )

    def jacobian(self, inputs: ArrayLike) -> Array:
        """Derivatives d output / d input, (..., m, d) for inputs (..., d), physical units."""
        z = self.input_scaler.normalize_inputs(inputs)
        k = _kernel(z, self.centers, self.bandwidth)
        offset = z[..., None, :] - self.centers
        normalized = -np.einsum("...n,nm,...nd->...md", k, self.coefficients, offset)
        scale = self.output_scaler.scale[:, None] / self.input_scaler.scale
        return np.asarray(normalized / self.bandwidth**2 * scale)

    def variance(self, inputs: ArrayLike) -> Array:
        """Gaussian process variance 1 - k' (K + ridge I)^-1 k, (..., m) for inputs (..., d).

        It is the variance of the normalized output without noise: 0 is certain, 1 is the
        prior far from all data. The noise variance in the same units is ``ridge``.
        """
        k = _kernel(self.input_scaler.normalize_inputs(inputs), self.centers, self.bandwidth)
        explained = np.stack([np.sum((k @ inverse) * k, axis=-1) for inverse in self.inverses], -1)
        return np.asarray(np.clip(1 - explained, 0, 1))


@dataclass(frozen=True, slots=True, eq=False)
class Selection:
    """Hyperparameters with the smallest leave-one-out error on a grid."""

    bandwidth: float
    ridge: Array  # one per output
    loo_mse: Array  # normalized outputs, shape (bandwidths, ridges, m)
    at_edge: bool  # a selected value is the first or last of its grid


def select(
    inputs: ArrayLike, outputs: ArrayLike, bandwidths: ArrayLike, ridges: ArrayLike
) -> Selection:
    """Search the grid; the criterion is the LOO mean square summed over normalized outputs."""
    u, y = _training_data(inputs, outputs)
    widths, lambdas = (np.asarray(grid, dtype=np.float64) for grid in (bandwidths, ridges))
    _check_positive(np.concatenate([widths, lambdas]))
    z, target = Scaler.fit(u).normalize(u), _output_scaler(y).normalize(y)
    loo_mse = np.empty((widths.size, lambdas.size, y.shape[1]))
    for i, width in enumerate(widths):
        values, vectors = np.linalg.eigh(_kernel(z, z, float(width)))
        projected = vectors.T @ target
        for j, ridge in enumerate(lambdas):
            inverse = 1 / (values + ridge)
            alpha = vectors @ (inverse[:, None] * projected)
            loo_mse[i, j] = np.mean((alpha / (vectors**2 @ inverse)[:, None]) ** 2, axis=0)
    best_width = int(np.argmin(loo_mse.min(axis=1).sum(axis=1)))
    best_ridges = np.argmin(loo_mse[best_width], axis=0)
    return Selection(
        bandwidth=float(widths[best_width]),
        ridge=lambdas[best_ridges],
        loo_mse=loo_mse,
        at_edge=best_width in (0, widths.size - 1)
        or bool(np.any(np.isin(best_ridges, (0, lambdas.size - 1)))),
    )


def _kernel(a: Array, b: Array, bandwidth: float) -> Array:
    """RBF kernel between points a (..., d) and b (n, d), shape (..., n)."""
    distance = np.sum((a[..., None, :] - b) ** 2, axis=-1)
    return np.asarray(np.exp(-distance / (2 * bandwidth**2)))


def _solve(gram: Array, y: Array, ridges: Array) -> tuple[Array, Array, Array]:
    """Coefficients, leave-one-out errors and (K + ridge I)^-1 of every output.

    With G = K + ridge I and H = K G^-1: y - H y = ridge G^-1 y and I - H = ridge G^-1, so
    the LOO error (y_i - f(u_i)) / (1 - H_ii) equals alpha_i / (G^-1)_ii.
    """
    alpha, loo = np.empty_like(y), np.empty_like(y)
    inverses = np.empty((len(ridges), *gram.shape))
    for j, ridge in enumerate(ridges):
        inverses[j] = inverse = np.linalg.inv(gram + ridge * np.eye(len(gram)))
        alpha[:, j] = inverse @ y[:, j]
        loo[:, j] = alpha[:, j] / np.diag(inverse)
    return alpha, loo, inverses


def _training_data(inputs: ArrayLike, outputs: ArrayLike) -> tuple[Array, Array]:
    u, y = (np.asarray(data, dtype=np.float64) for data in (inputs, outputs))
    if u.ndim != 2 or y.ndim != 2 or len(u) != len(y) or len(u) < 2:
        raise ValueError(f"expected inputs (n, d) and outputs (n, m), got {u.shape}, {y.shape}")
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(y))):
        raise ValueError("training data must be finite")
    return u, y


def _output_scaler(y: Array) -> Scaler:
    if np.any(np.ptp(y, axis=0) == 0):
        raise ValueError("an output is constant in the training data")
    return Scaler.fit(y)


def _check_positive(values: Array) -> None:
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("bandwidth and ridge must be positive and finite")
