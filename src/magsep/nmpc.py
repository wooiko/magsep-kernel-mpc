"""Nonlinear MPC: the program of ``PredictiveController`` solved to convergence.

``PredictiveController`` linearizes once per step. Here the linearization and the QP are
repeated around the new solution (sequential quadratic programming with a Gauss-Newton
Hessian) until the inputs stop changing. Inputs and moves have linear limits, so every point
between two feasible plans is feasible, and the line search needs only the true objective.
"""

from dataclasses import replace

import numpy as np

from magsep.mpc import Plan, PredictiveController
from magsep.statics import Array

ITERATIONS = 30
STEP_TOLERANCE = 1e-3  # largest change of the inputs, in units of the move limits
SHORTEST_STEP = 2.0**-10


class NonlinearController(PredictiveController):
    """MPC with the nonlinear prediction, searched from the shifted previous plan.

    The solution is a local one: the grade has a maximum over the density, so a setpoint can
    be met on both sides of it.
    """

    def _optimize(self, path: Array, applied: Array, correction: Array, reference: Array) -> Plan:
        plan = super()._optimize(path, applied, correction, reference)
        inputs = plan.inputs
        cost, outputs = self.objective(inputs, applied, correction, reference)
        active = self.limits.move > 0
        for _ in range(ITERATIONS):
            plan = super()._optimize(inputs, applied, correction, reference)
            change = plan.inputs - inputs
            if np.max(np.abs(change[:, active]) / self.limits.move[active]) < STEP_TOLERANCE:
                break
            length = 1.0
            while length >= SHORTEST_STEP:
                trial = inputs + length * change
                trial_cost, trial_outputs = self.objective(trial, applied, correction, reference)
                if trial_cost < cost:
                    break
                length /= 2
            else:
                break  # no descent left within the accuracy of the QP
            inputs, cost, outputs = trial, trial_cost, trial_outputs
        return replace(plan, inputs=inputs, outputs=outputs, cost=cost)

    def objective(
        self, inputs: Array, applied: Array, correction: Array, reference: Array
    ) -> tuple[float, Array]:
        """Objective of a plan u(k) ... u(k+Np-1) and its predicted readings."""
        s, limits = self.settings, self.limits
        weights, free = self.predictor.response(s.horizon)
        outputs = free + weights @ self.model.predict(inputs) + correction
        violation = np.maximum(
            0, np.maximum(limits.output_low - outputs, outputs - limits.output_high)
        )
        time_weight = np.ones(s.horizon)
        time_weight[-1] += s.terminal_weight
        moves = np.diff(np.vstack([applied, inputs]), axis=0)
        cost = (
            np.sum(time_weight[:, None] * (outputs - reference) ** 2 * s.output_weight)
            + s.soft_weight * np.sum(violation**2 * s.output_weight)
            + np.sum(moves**2 * self.move_penalty)
        )
        return float(cost), outputs
