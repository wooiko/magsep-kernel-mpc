"""Convex quadratic programs: OSQP with SLSQP as the backup solver."""

from dataclasses import dataclass

import numpy as np
import osqp
from scipy.optimize import LinearConstraint, minimize
from scipy.sparse import csc_matrix, triu

from magsep.statics import Array

TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True, eq=False)
class QuadraticProgram:
    """Minimize x'Px/2 + q'x subject to lower <= Ax <= upper; bounds may be infinite."""

    P: Array
    q: Array
    A: Array
    lower: Array
    upper: Array

    def violation(self, x: Array) -> float:
        """Largest violation of a constraint."""
        value = self.A @ x
        return float(np.max(np.maximum(self.lower - value, value - self.upper), initial=0.0))


def solve(problem: QuadraticProgram, start: Array) -> tuple[Array, str] | None:
    """Solution and the name of the solver that found it, None if both solvers fail."""
    for name, solver in (("osqp", solve_osqp), ("slsqp", solve_slsqp)):
        x = solver(problem, start)
        if x is not None and problem.violation(x) < 100 * TOLERANCE:
            return x, name
    return None


def solve_osqp(problem: QuadraticProgram, start: Array) -> Array | None:
    """Solve with OSQP; None unless it reports full accuracy.

    If the minimum without constraints is feasible, it is the solution and OSQP is not called:
    it could not polish such a solution, and prints a message about it even when not verbose.
    """
    free = _unconstrained(problem)
    if free is not None and problem.violation(free) <= 0:
        return free
    solver = osqp.OSQP()
    solver.setup(
        triu(csc_matrix(problem.P), format="csc"),
        problem.q,
        csc_matrix(problem.A),
        problem.lower,
        problem.upper,
        eps_abs=TOLERANCE,
        eps_rel=TOLERANCE,
        max_iter=20_000,
        polishing=True,
        verbose=False,
    )
    solver.warm_start(x=start)
    result = solver.solve(raise_error=False)
    if result.info.status_val != osqp.SolverStatus.OSQP_SOLVED:
        return None
    return np.array(result.x, dtype=np.float64)


def _unconstrained(problem: QuadraticProgram) -> Array | None:
    """Minimum without constraints, None if the Hessian is singular."""
    try:
        return np.asarray(np.linalg.solve(problem.P, -problem.q))
    except np.linalg.LinAlgError:
        return None


def solve_slsqp(problem: QuadraticProgram, start: Array) -> Array | None:
    """Solve with SLSQP from SciPy; None unless it converges."""

    def cost(x: Array) -> float:
        return float(0.5 * x @ problem.P @ x + problem.q @ x)

    def gradient(x: Array) -> Array:
        return np.asarray(problem.P @ x + problem.q)

    result = minimize(
        cost,
        start.ravel(),
        jac=gradient,
        method="SLSQP",
        constraints=LinearConstraint(problem.A, problem.lower, problem.upper),
        options={"ftol": TOLERANCE**2, "maxiter": 500},
    )
    return np.array(result.x, dtype=np.float64) if result.success else None
