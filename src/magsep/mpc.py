"""Predictive control with a static model linearized along the previous plan.

Every step the static model is linearized around the shifted previous solution, a QP is
solved for the moves, and the first move is applied. Two predictors turn static outputs
into readings: ``StaticPredictor`` (no dynamics) and ``DynamicPredictor`` (first-order lag
and dead time). Equations and design choices are in CONTROL.md.

Timing: ``command`` is called with the reading y(k) and the input u(k-1) applied before
it, and returns u(k). The prediction covers y(k+1) ... y(k+Np).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from magsep.config import Config
from magsep.process import MOVE_LIMITS, input_range
from magsep.qp import QuadraticProgram, solve
from magsep.statics import Array

StaticFunction = Callable[[Array], Array]


class StaticModel(Protocol):
    """Steady-state model of the outputs with derivatives, such as ``KernelRidge``."""

    def predict(self, inputs: ArrayLike, /) -> Array: ...

    def jacobian(self, inputs: ArrayLike, /) -> Array: ...


class Predictor(Protocol):
    """Turns steady-state outputs of the model into predicted readings."""

    def update(self, target: Array) -> Array:
        """Advance by a step whose input has steady-state output ``target``.

        Returns the prediction of the reading at the end of that step. The first call
        sets the steady state of ``target``.
        """
        ...

    def response(self, horizon: int) -> tuple[Array, Array]:
        """Weights W (Np, Np) and free part (Np, m): future readings = free + W targets."""
        ...


class StaticPredictor:
    """The reading follows the input at once: y(k+1) = f(u(k))."""

    def __init__(self, outputs: int = 2) -> None:
        self._outputs = outputs

    def update(self, target: Array) -> Array:
        return target

    def response(self, horizon: int) -> tuple[Array, Array]:
        return np.eye(horizon), np.zeros((horizon, self._outputs))


class DynamicPredictor:
    """First-order lag and dead time, exact for inputs held over a step."""

    def __init__(self, dead_time: float, time_constant: float, period: float) -> None:
        self._delay = math.floor(dead_time / period)
        part = dead_time / period - self._delay
        self._decay = math.exp(-period / time_constant)
        # Reading of a step: the output (1 - part) into it, see magsep.process.
        self._decay_to_reading = math.exp(-(1 - part) * period / time_constant)
        self._state: Array | None = None
        self._readings: list[Array] = []

    def update(self, target: Array) -> Array:
        if self._state is None:
            self._state = target
            self._readings = [target] * (self._delay + 1)
        else:
            reading = target + (self._state - target) * self._decay_to_reading
            self._readings = [*self._readings[1:], reading]
            self._state = target + (self._state - target) * self._decay
        return self._readings[0]

    def response(self, horizon: int) -> tuple[Array, Array]:
        if self._state is None:
            raise RuntimeError("update must be called first")
        weights, free = np.zeros((horizon, horizon)), np.zeros((horizon, self._state.size))
        # State before future step j is lag @ targets + decay^j * state.
        lag, state = np.zeros(horizon), self._state
        for i in range(horizon):
            if i < self._delay:
                free[i] = self._readings[i + 1]
                continue
            j = i - self._delay
            weights[i] = self._decay_to_reading * lag
            weights[i, j] += 1 - self._decay_to_reading
            free[i] = self._decay_to_reading * state
            lag = self._decay * lag
            lag[j] += 1 - self._decay
            state = self._decay * state
        return weights, free


@dataclass(frozen=True, slots=True, eq=False)
class Settings:
    """Tuning of the controller; the defaults are the starting point given by the method."""

    horizon: int = 10
    control_horizon: int = 3
    output_weight: Array = field(default_factory=lambda: np.array([1 / 12**2, 1 / 40**2]))
    terminal_weight: float = 1.0  # extra weight of the last predicted output
    soft_weight: float = 100.0  # penalty of a squared limit violation, times output_weight
    move_factor: Array = field(default_factory=lambda: np.ones(3))  # multiplies R0, per input

    def __post_init__(self) -> None:
        if not 1 <= self.control_horizon <= self.horizon:
            raise ValueError("the control horizon must be between 1 and the horizon")
        if np.any(self.output_weight <= 0) or self.soft_weight <= 0 or self.terminal_weight < 0:
            raise ValueError("weights must be positive")
        if np.any(self.move_factor <= 0):
            raise ValueError("weights must be positive")


@dataclass(frozen=True, slots=True, eq=False)
class Limits:
    """Hard limits of the inputs and their moves, soft limits of the outputs."""

    input_low: Array
    input_high: Array
    move: Array  # largest change per step; an input with zero is not controlled
    output_low: Array
    output_high: Array

    @classmethod
    def from_config(cls, config: Config) -> "Limits":
        low, high = input_range(config)
        grade, recovery = config["grade"], config["recovery"]
        if grade.high is None or recovery.low is None or recovery.high is None:
            raise ValueError("grade and recovery need a range")
        return cls(
            input_low=low,
            input_high=high,
            move=np.array([config[name].value for name in MOVE_LIMITS]),
            output_low=np.array([config["grade_requirement"].value, recovery.low]),
            output_high=np.array([grade.high, recovery.high]),
        )

    def move_penalty(self) -> Array:
        """R0 = 1 / move^2 for controlled inputs, zero for the others."""
        penalty = np.zeros_like(self.move)
        np.divide(1.0, self.move**2, out=penalty, where=self.move > 0)
        return penalty


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """Solution of one step."""

    path: Array  # inputs around which the model was linearized, shape (Np, d)
    inputs: Array  # u(k) ... u(k+Np-1), shape (Np, d)
    outputs: Array  # linearized prediction y(k+1) ... y(k+Np), shape (Np, m)
    correction: Array  # e(k), added to every prediction
    cost: float  # objective at the solution, soft limits included
    solver: str  # "osqp", "slsqp", or "hold" when both failed


class PredictiveController:
    """MPC over any static model.

    ``model`` and ``move_penalty`` may be changed between steps. ``predictor`` keeps past
    outputs of the model, so with a very different model it has to be rebuilt too.
    """

    def __init__(
        self,
        model: StaticModel,
        predictor: Predictor,
        limits: Limits,
        settings: Settings | None = None,
    ) -> None:
        self.model = model
        self.predictor = predictor
        self.limits = limits
        self.settings = settings or Settings()
        self.move_penalty = limits.move_penalty() * self.settings.move_factor
        self.plan: Plan | None = None

    def command(self, measured: Array | None, applied: Array, reference: Array) -> Array:
        """Next input from the reading, the input applied before it, and the setpoint.

        Without a reading (None) the last correction is kept.
        """
        predicted = self.predictor.update(self.model.predict(applied))
        if measured is not None:
            correction = measured - predicted
        else:
            correction = np.zeros_like(predicted) if self.plan is None else self.plan.correction
        self.plan = self._optimize(self.next_path(applied), applied, correction, reference)
        return np.array(self.plan.inputs[0])

    def next_path(self, applied: Array) -> Array:
        """Inputs around which the next ``command`` linearizes: the last plan, shifted."""
        if self.plan is None:
            return np.tile(applied, (self.settings.horizon, 1))
        return np.vstack([self.plan.inputs[1:], self.plan.inputs[-1:]])

    def _optimize(self, path: Array, applied: Array, correction: Array, reference: Array) -> Plan:
        s, limits = self.settings, self.limits
        n, nc, m = s.horizon, s.control_horizon, reference.size
        active = np.flatnonzero(limits.move > 0)
        d = active.size
        move = limits.move[active]

        # Moves are scaled by their limits: x = (du(0)/move, ..., du(Nc-1)/move, slacks).
        # steps[j] maps the scaled moves to u(k+j) - applied for the active inputs.
        held = np.minimum(np.arange(n), nc - 1)
        cumulative = (np.arange(nc) <= held[:, None]).astype(np.float64)
        steps = np.einsum("jl,ab->jalb", cumulative, np.diag(move)).reshape(n, d, nc * d)

        jacobian = self.model.jacobian(path)
        base = self.model.predict(path) + np.einsum("jma,ja->jm", jacobian, applied - path)
        weights, free = self.predictor.response(n)
        constant = free + weights @ base + correction
        theta = np.einsum("ij,jma,jax->imx", weights, jacobian[:, :, active], steps)

        # Outputs in units where their weight is one; slacks are in the same units.
        root = np.sqrt(s.output_weight)
        theta = (theta * root[:, None]).reshape(n * m, nc * d)
        error = ((constant - reference) * root).ravel()
        time_weight = np.ones(n)
        time_weight[-1] += s.terminal_weight
        q_bar = np.repeat(time_weight, m)
        r_bar = np.tile(self.move_penalty[active] * move**2, nc)

        moves, slacks = nc * d, n * m
        hessian = np.zeros((moves + slacks, moves + slacks))
        hessian[:moves, :moves] = 2 * (theta.T @ (q_bar[:, None] * theta) + np.diag(r_bar))
        hessian[moves:, moves:] = 2 * s.soft_weight * np.eye(slacks)
        gradient = np.concatenate([2 * theta.T @ (q_bar * error), np.zeros(slacks)])

        inputs = steps[:nc].reshape(nc * d, moves) / np.tile(move, nc)[:, None]
        low = np.tile((limits.input_low - applied)[active] / move, nc)
        high = np.tile((limits.input_high - applied)[active] / move, nc)
        below = ((limits.output_low - constant) * root).ravel()
        above = ((limits.output_high - constant) * root).ravel()
        one, none = np.eye(slacks), np.zeros((nc * d, slacks))
        unlimited = np.full(slacks, np.inf)
        problem = QuadraticProgram(
            P=hessian,
            q=gradient,
            A=np.block(
                [
                    [np.eye(moves), none],
                    [inputs, none],
                    [theta, one],
                    [theta, -one],
                    [np.zeros((slacks, moves)), one],
                ]
            ),
            lower=np.concatenate([-np.ones(moves), low, below, -unlimited, np.zeros(slacks)]),
            upper=np.concatenate([np.ones(moves), high, unlimited, above, unlimited]),
        )
        # Holding the input is always feasible: the slacks take any output violation.
        start = np.concatenate([np.zeros(moves), np.maximum(0, np.maximum(below, -above))])
        solution = solve(problem, start)
        x, solver = solution if solution is not None else (start, "hold")

        planned = np.tile(applied, (n, 1))
        # The solver meets the limits within its tolerance; remove that rest.
        scaled = np.clip(x[:moves], -1, 1)
        planned[:, active] += steps @ scaled
        planned = np.clip(planned, limits.input_low, limits.input_high)
        return Plan(
            path=path,
            inputs=planned,
            outputs=reference + (error + theta @ x[:moves]).reshape(n, m) / root,
            correction=correction,
            cost=float(0.5 * x @ hessian @ x + gradient @ x + q_bar @ error**2),
            solver=solver,
        )
