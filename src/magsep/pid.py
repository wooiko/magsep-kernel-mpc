"""Two-loop PID control, with fixed gains or with gains that follow an estimated model.

Density controls the grade and flow controls the recovery. The grade has a maximum over the
density, so the density loop works only on the low side of the maximum. Reasons are in
BASELINES.md.
"""

from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from magsep.identification import Dataset
from magsep.krr import Scaler
from magsep.mpc import Limits, Predictor
from magsep.statics import Array

LOOPS = (1, 2)  # input of each output: density for the grade, flow for the recovery
DERIVATIVE_FILTER = 8.0  # N: the derivative is filtered with the time constant Td / N
GAIN_RANGE = 3.0  # adapted process gains stay within this factor of the initial ones


@dataclass(frozen=True, slots=True, eq=False)
class LoopModel:
    """Both outputs as quadratic polynomials of density and flow, by least squares.

    With normalized r and q the terms are (1, r, r^2, q, q^2).
    """

    coefficients: Array  # shape (5, 2)
    covariance: Array  # of the coefficients, in units of the noise variance, shape (5, 5)
    input_scaler: Scaler

    @classmethod
    def fit(cls, data: Dataset) -> Self:
        scaler = Scaler.fit(data.inputs)
        terms = _terms(scaler.normalize(data.inputs))
        coefficients = np.asarray(np.linalg.lstsq(terms, data.measured)[0], dtype=np.float64)
        covariance = np.asarray(np.linalg.inv(terms.T @ terms), dtype=np.float64)
        return cls(coefficients, covariance, scaler)

    def gains(self, point: Array) -> Array:
        """d grade / d density and d recovery / d flow at an input."""
        z = self.input_scaler.normalize(point)
        c, scale = self.coefficients, self.input_scaler.scale
        return np.array(
            [
                (c[1, 0] + 2 * c[2, 0] * z[1]) / scale[1],
                (c[3, 1] + 2 * c[4, 1] * z[2]) / scale[2],
            ]
        )

    def best_density(self, low: float, high: float) -> float:
        """Density of the highest grade within the limits."""
        slope, curvature = self.coefficients[1, 0], self.coefficients[2, 0]
        if curvature >= 0:  # no maximum inside: the better end
            return high if self._grade(high) >= self._grade(low) else low
        peak = self.input_scaler.mean[1] - slope / (2 * curvature) * self.input_scaler.scale[1]
        return float(np.clip(peak, low, high))

    def _grade(self, density: float) -> float:
        r = (density - self.input_scaler.mean[1]) / self.input_scaler.scale[1]
        return float(self.coefficients[1, 0] * r + self.coefficients[2, 0] * r**2)

    def updated(self, point: Array, reading: Array, drift: Array) -> Self:
        """Recursive least squares; ``drift`` is added to the covariance before the update."""
        terms = _terms(self.input_scaler.normalize(point)[None])[0]
        covariance = self.covariance + drift
        weight = covariance @ terms / (1 + terms @ covariance @ terms)
        covariance = covariance - np.outer(weight, terms @ covariance)
        return replace(
            self,
            coefficients=self.coefficients + np.outer(weight, reading - terms @ self.coefficients),
            covariance=(covariance + covariance.T) / 2,
        )


def _terms(z: Array) -> Array:
    r, q = z[:, 1], z[:, 2]
    return np.column_stack([np.ones_like(r), r, r**2, q, q**2])


@dataclass(frozen=True, slots=True, eq=False)
class PidSettings:
    """One value per loop: grade by density, recovery by flow.

    ``gain`` is dimensionless: controller gain times process gain. The defaults follow the SIMC
    rule for a first-order process with dead time, see BASELINES.md.
    """

    gain: Array
    integral_time: Array  # s
    derivative_time: Array  # s

    def __post_init__(self) -> None:
        if np.any(self.gain <= 0) or np.any(self.integral_time <= 0):
            raise ValueError("gains and integral times must be positive")
        if np.any(self.derivative_time < 0):
            raise ValueError("derivative times must not be negative")

    @classmethod
    def simc(cls, dead_time: float, time_constant: float, period: float) -> Self:
        """SIMC rules with the closed-loop time constant equal to the effective dead time.

        Holding an input over a period adds half of it to the dead time.
        """
        delay = dead_time + period / 2
        return cls(
            gain=np.full(2, time_constant / (2 * delay)),
            integral_time=np.full(2, min(time_constant, 8 * delay)),
            derivative_time=np.zeros(2),
        )


class PidController:
    """Position form with a limited integral.

    With ``tracking`` the loop model is updated with every reading: the process gains and the
    density of the highest grade then follow it.
    """

    def __init__(
        self,
        model: LoopModel,
        limits: Limits,
        settings: PidSettings,
        period: float,
        *,
        tracking: float = 0.0,
        input_lag: Predictor | None = None,
    ) -> None:
        """``tracking`` is the growth of the covariance per step as a share of the initial one.

        ``input_lag`` turns inputs into those to which the readings belong; tracking needs it.
        """
        if tracking < 0 or (tracking > 0 and input_lag is None):
            raise ValueError("tracking must not be negative and needs the lag of the inputs")
        self.model = model
        self.limits = limits
        self.settings = settings
        self._period = period
        self._drift = tracking * model.covariance
        self._input_lag = input_lag if tracking > 0 else None
        # Average slope over the low side of the maximum; mean slope over the data for the flow.
        middle = model.input_scaler.mean.copy()
        middle[1] = (limits.input_low[1] + self.best_density) / 2
        self._initial_gains = model.gains(middle)
        if self._initial_gains[0] <= 0 or self._initial_gains[1] >= 0:
            raise ValueError("the data do not show a grade rising to its maximum over the density")
        self.gains = self._initial_gains
        self._integral: Array | None = None
        self._last: Array | None = None  # reading
        self._derivative = np.zeros(2)
        self._commanded = np.zeros(2)

    @property
    def best_density(self) -> float:
        low, high = self.limits.input_low[1], self.limits.input_high[1]
        return self.model.best_density(float(low), float(high))

    def command(self, measured: Array, applied: Array, reference: Array) -> Array:
        """Next input from the reading, the input applied before it, and the setpoint."""
        s, loops = self.settings, list(LOOPS)
        now = applied[loops]
        if self._integral is None or self._last is None:
            self._integral, self._last, self._commanded = now.copy(), measured, now
        if self._input_lag is not None:
            self._follow(self._input_lag.update(applied), measured)

        gain = s.gain / self.gains
        error = reference - measured
        low = self.limits.input_low[loops]
        high = self.limits.input_high[loops].copy()
        high[0] = self.best_density

        filter_time = s.derivative_time / DERIVATIVE_FILTER
        change = -gain * s.derivative_time * (measured - self._last)
        self._derivative = (filter_time * self._derivative + change) / (filter_time + self._period)
        self._last = measured

        # Do not integrate further away from an input that the actuator could not reach.
        step = gain * self._period / s.integral_time * error
        blocked = (self._commanded - now) * step > 1e-9
        self._integral = np.clip(self._integral + np.where(blocked, 0.0, step), low, high)
        self._commanded = np.clip(self._integral + gain * error + self._derivative, low, high)
        command = np.array(applied)
        command[loops] = self._commanded
        return command

    def _follow(self, point: Array, measured: Array) -> None:
        self.model = self.model.updated(point, measured, self._drift)
        # Signs stay those of the initial gains: the loops keep their side of the maximum.
        ratio = self.model.gains(point) / self._initial_gains
        self.gains = self._initial_gains * np.clip(ratio, 1 / GAIN_RANGE, GAIN_RANGE)
