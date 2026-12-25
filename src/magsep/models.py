"""Static models of the baseline methods, identified from the same samples as K-MPC.

Each has ``predict`` and ``jacobian``, so ``PredictiveController`` accepts it like the
kernel model. Reasons for the forms are in BASELINES.md.
"""

import warnings
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from magsep.identification import Dataset
from magsep.krr import Scaler
from magsep.statics import Array

HIDDEN_UNITS = (4, 8, 16)
WEIGHT_DECAYS = np.geomspace(1e-2, 1e2, 9)
FOLDS = 5


@dataclass(frozen=True, slots=True, eq=False)
class Affine:
    """y = mean + G (u - input mean), by least squares over all the samples."""

    gain: Array  # physical units, shape (m, d); zero for an input constant in the data
    output_mean: Array
    input_scaler: Scaler

    @classmethod
    def fit(cls, data: Dataset) -> Self:
        scaler = Scaler.fit(data.inputs)
        mean = data.measured.mean(axis=0)
        slopes = np.linalg.lstsq(scaler.normalize(data.inputs), data.measured - mean)[0]
        return cls(slopes.T / scaler.scale, mean, scaler)

    def predict(self, inputs: ArrayLike, /) -> Array:
        z = self.input_scaler.normalize_inputs(inputs)
        slopes = self.gain * np.where(
            np.isinf(self.input_scaler.scale), 0.0, self.input_scaler.scale
        )
        return np.asarray(self.output_mean + z @ slopes.T)

    def jacobian(self, inputs: ArrayLike, /) -> Array:
        z = self.input_scaler.normalize_inputs(inputs)
        return np.broadcast_to(self.gain, (*z.shape[:-1], *self.gain.shape))


@dataclass(frozen=True, slots=True, eq=False)
class GreyBox:
    """The form of the process characteristics at constant induction, fitted coefficients.

    ::

        grade    = a0 + a1 r + a2 r^2 + a3 q             with r = rho - centre, q = Q - centre
        recovery = b0 (1 + b1 r) (1 - exp(-b2 / Q))
    """

    grade: Array  # a0 ... a3, normalized r and q
    recovery: Array  # b0, b1 (normalized r), b2 in m^3/h
    input_scaler: Scaler

    @classmethod
    def fit(cls, data: Dataset) -> Self:
        scaler = Scaler.fit(data.inputs)
        if not np.isinf(scaler.scale[0]):
            raise ValueError("the grey-box model needs data at constant induction")
        _, r, q = scaler.normalize(data.inputs).T
        flow = data.inputs[:, 2]
        terms = np.column_stack([np.ones_like(r), r, r**2, q])
        grade = np.linalg.lstsq(terms, data.measured[:, 0])[0]

        def residual(b: Array) -> Array:
            scaled = b[0] * (1 + b[1] * r) * (1 - np.exp(-b[2] * flow.mean() / flow))
            return np.asarray(scaled - data.measured[:, 1])

        # Recovery cannot exceed 100 %, which bounds b0. The flow scale starts at the mean flow.
        fit = least_squares(residual, [90.0, 0.0, 1.0], bounds=([1, -1, 1e-3], [100, 1, 1e3]))
        if not fit.success:
            raise RuntimeError(f"the recovery model was not fitted: {fit.message}")
        return cls(grade, fit.x * np.array([1, 1, flow.mean()]), scaler)

    def predict(self, inputs: ArrayLike, /) -> Array:
        z, flow = self.input_scaler.normalize_inputs(inputs), np.asarray(inputs)[..., 2]
        r, q = z[..., 1], z[..., 2]
        a, b = self.grade, self.recovery
        grade = a[0] + a[1] * r + a[2] * r**2 + a[3] * q
        recovery = b[0] * (1 + b[1] * r) * (1 - np.exp(-b[2] / flow))
        return np.stack([grade, recovery], axis=-1)

    def jacobian(self, inputs: ArrayLike, /) -> Array:
        z, flow = self.input_scaler.normalize_inputs(inputs), np.asarray(inputs)[..., 2]
        r, a, b = z[..., 1], self.grade, self.recovery
        _, density_scale, flow_scale = self.input_scaler.scale
        passed = np.exp(-b[2] / flow)
        result = np.zeros((*r.shape, 2, 3))
        result[..., 0, 1] = (a[1] + 2 * a[2] * r) / density_scale
        result[..., 0, 2] = a[3] / flow_scale
        result[..., 1, 1] = b[0] * b[1] * (1 - passed) / density_scale
        result[..., 1, 2] = -b[0] * (1 + b[1] * r) * passed * b[2] / flow**2
        return result


@dataclass(frozen=True, slots=True, eq=False)
class Neural:
    """Network with one tanh layer and a linear output, on normalized inputs and outputs."""

    hidden_weights: Array  # (d, h)
    hidden_bias: Array
    output_weights: Array  # (h, m)
    output_bias: Array
    input_scaler: Scaler
    output_scaler: Scaler

    @classmethod
    def fit(cls, data: Dataset, units: int, decay: float, seed: int = 0) -> Self:
        """``decay`` is the L2 penalty of the weights, ``seed`` sets the initial weights."""
        inputs, outputs = Scaler.fit(data.inputs), Scaler.fit(data.measured)
        network = MLPRegressor(
            hidden_layer_sizes=(units,),
            activation="tanh",
            solver="lbfgs",
            alpha=decay,
            max_iter=2000,
            max_fun=10**6,
            random_state=seed,
        )
        with warnings.catch_warnings():
            # An unfinished fit is still a model; cross-validation judges it.
            warnings.simplefilter("ignore", ConvergenceWarning)
            network.fit(inputs.normalize(data.inputs), outputs.normalize(data.measured))
        (hidden, output), (hidden_bias, output_bias) = network.coefs_, network.intercepts_
        return cls(hidden, hidden_bias, output, output_bias, inputs, outputs)

    def predict(self, inputs: ArrayLike, /) -> Array:
        normalized = self._hidden(inputs) @ self.output_weights + self.output_bias
        return np.asarray(self.output_scaler.mean + self.output_scaler.scale * normalized)

    def jacobian(self, inputs: ArrayLike, /) -> Array:
        slope = 1 - self._hidden(inputs) ** 2
        normalized = np.einsum("dh,...h,hm->...md", self.hidden_weights, slope, self.output_weights)
        scale = self.output_scaler.scale[:, None] / self.input_scaler.scale
        return np.asarray(normalized * scale)

    def _hidden(self, inputs: ArrayLike) -> Array:
        z = self.input_scaler.normalize_inputs(inputs)
        return np.asarray(np.tanh(z @ self.hidden_weights + self.hidden_bias))


def identify_neural(data: Dataset, seed: int = 0) -> tuple[Neural, int, float]:
    """Choose units and weight decay by cross-validation and fit to all the samples.

    The criterion is that of the kernel model: the mean square error to the readings, summed
    over the normalized outputs. Returns the model, its number of units and its decay.
    """
    fold = np.arange(len(data)) % FOLDS
    spread = data.measured.std(axis=0)
    scores: dict[tuple[int, float], float] = {}
    for units in HIDDEN_UNITS:
        for decay in WEIGHT_DECAYS.tolist():
            total = 0.0
            for i in range(FOLDS):
                model = Neural.fit(_rows(data, fold != i), units, decay, seed)
                held_out = _rows(data, fold == i)
                error = (model.predict(held_out.inputs) - held_out.measured) / spread
                total += float(np.sum(error**2))
            scores[units, decay] = total
    units, decay = min(scores, key=lambda key: scores[key])
    return Neural.fit(data, units, decay, seed), units, decay


def _rows(data: Dataset, rows: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> Dataset:
    return Dataset(data.inputs[rows], data.measured[rows], data.clean[rows])
