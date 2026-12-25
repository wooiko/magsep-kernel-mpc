import numpy as np
import pytest

from magsep import qp
from magsep.qp import QuadraticProgram


def random_problem(seed: int) -> QuadraticProgram:
    rng = np.random.default_rng(seed)
    root = rng.standard_normal((6, 6))
    return QuadraticProgram(
        P=root @ root.T + 0.1 * np.eye(6),
        q=3 * rng.standard_normal(6),
        A=np.vstack([np.eye(6), rng.standard_normal((3, 6))]),
        lower=np.concatenate([-np.full(6, 0.3), np.full(3, -np.inf)]),
        upper=np.concatenate([np.full(6, 0.3), np.full(3, 0.2)]),
    )


@pytest.mark.parametrize("seed", range(5))
def test_both_solvers_find_the_same_feasible_minimum(seed: int) -> None:
    problem = random_problem(seed)
    a, b = qp.solve_osqp(problem, np.zeros(6)), qp.solve_slsqp(problem, np.zeros(6))
    assert a is not None and b is not None
    assert a == pytest.approx(b, abs=1e-4)
    assert max(problem.violation(a), problem.violation(b)) < 1e-5
    assert problem.violation(a + 1) > 0.5


def test_backup_solver_takes_over(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = random_problem(1)
    expected = qp.solve(problem, np.zeros(6))
    monkeypatch.setattr(qp, "solve_osqp", lambda *_: None)
    backup = qp.solve(problem, np.zeros(6))
    assert expected is not None and backup is not None
    assert (expected[1], backup[1]) == ("osqp", "slsqp")
    assert backup[0] == pytest.approx(expected[0], abs=1e-4)


def test_infeasible_problem_has_no_solution() -> None:
    a = np.array([[1.0], [1.0]])
    problem = QuadraticProgram(
        np.eye(1), np.zeros(1), a, np.array([1.0, -np.inf]), np.array([np.inf, -1.0])
    )
    assert qp.solve(problem, np.zeros(1)) is None
