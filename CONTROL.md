# Kernel-based predictive control

Code: [`mpc.py`](src/magsep/mpc.py) (controller), [`qp.py`](src/magsep/qp.py) (solvers),
[`kmpc.py`](src/magsep/kmpc.py) (K-MPC with the identified model and its checks) and
[`simulation.py`](src/magsep/simulation.py) (closed loop). Figures below are printed by
`uv run python -m magsep.kmpc`, except where noted. They check the controller. They are not
the comparison of methods, whose protocol is fixed separately.

## Method

At step k the controller gets the reading y(k) and the input u(k−1) that was really applied.
It minimizes, over the moves Δu(k) … Δu(k+Nc−1),

    J = Σᵢ₌₁..Np ‖y(k+i) − r‖²_Q + ‖y(k+Np) − r‖²_Q + Σⱼ₌₀..Nc−1 ‖Δu(k+j)‖²_R + 100 Σ ‖s‖²_Q

with Np = 10, Nc = 3, Q = diag(1/12², 1/40²) and R₀ = diag(1/Δu²max). Only the first move is
applied.

1. **Correction.** e(k) = y(k) − ŷ(k | k−1) is added to every prediction.
2. **Linearization** of the KRR model around the previous solution shifted by one step, with a
   separate Jacobian for every step of the horizon.
3. **QP** with Hessian 2(ΘᵀQ̄Θ + R̄) for the moves.
4. **Hard limits** on inputs and moves, **soft limits** on outputs: grade 65–70 % Fe,
   recovery 55–96 %. The slacks s take any violation, so the QP always has a solution.

The two variants differ only in how steady-state outputs f(u) become readings:

- **static**: y(k+1) = f(u(k)). Lag and dead time are ignored, and end up in the correction.
- **dynamic**: f(u) goes through the nominal first-order lag and dead time. The prediction is
  linear in the future values of f, so the same QP is used. It is exact when the model and
  the time constants are; a test compares it with the process.

## Choices

- **ŷ(k | k−1) is the model output without earlier corrections.** Then e(k) is the whole
  difference between plant and model and acts as an integrator. If ŷ included the last
  correction, e(k) would be only its change, and an offset would remain.
- **The correction is not filtered**, as in the method, so all measurement noise enters
  the predictions. At a setpoint of 66 % Fe and σ = 1.5, a quarter of the readings are below
  65 % by noise alone (normal distribution), and the soft limit then reacts to noise.
- **Inputs that cannot move are left out of the QP.** The move limit of B is zero, so R₀ would
  be infinite. The three-input option uses the same code.
- **Slack penalty is quadratic**, 100 Q. A small violation therefore remains when the
  setpoint is beyond a limit.
- **Scaling.** Moves are divided by their limits and output errors by 1/√Q before the QP.
- **Solvers.** If the minimum without constraints is feasible, it is taken directly. Otherwise
  OSQP with tolerance 1e-6 and polishing, then SLSQP, then the last input is held.
  A solution is accepted only if it meets every constraint within 1e-4 of the scaled units.
  The first move is clipped to its limits to remove the solver tolerance.
- **The setpoint is constant over the horizon**: future changes are not announced.
- **The recovery setpoint is an argument.** The method gives none; the checks use the outputs
  of a known steady state.

## Checks

30 identification data sets (seeds 0–29), nominal ore; median [minimum, maximum]. Except for
the hard limits, the controller gets readings without noise. Errors are after 240 steps for
the flow disturbance and after 400 for the setpoint changes.

| | Static | Dynamic |
|---|---|---|
| Grade error after +100 m³/h of flow, % Fe | 0.0016 [0.0000, 0.0017] | 0.0016 [0.0001, 0.0018] |
| Recovery error after the same, % | 0.0012 [0.0000, 0.0020] | 0.0005 [−0.0014, 0.0014] |
| Grade error at a new setpoint, start at ρ = 1300, % Fe | 0.0007 [0.0002, 0.0070] | 0.0008 [−0.0001, 0.0025] |
| Largest increase of J between steps | 0.55 [0.07, 1.85] | 0 (below 1e-8) |
| Largest linearization error, grade, % Fe | 0.13 [0.04, 0.25] | 0.16 [0.08, 0.27] |
| Largest linearization error, recovery, % | 0.09 [0.04, 0.46] | 0.08 [0.03, 0.46] |
| Largest excess over a hard limit, with noise | 6e-14 | 6e-14 |
| Steps without OSQP, with noise | 0 | 0 |

- **The offset is removed.** Without a correction the flow disturbance would leave −6.7 %
  recovery ([`MODEL.md`](MODEL.md)).
- **J as a Lyapunov function.** With the dynamics in the prediction and constant conditions,
  J never grows. In the static variant it does, because the dead time looks like a
  disturbance. This is a numerical check of these runs, not a proof of stability.
- **Linearization error** stays within s²C/2 in all runs. Here s = ‖Δz‖/σ, and C is the
  largest norm of the model Hessian over the input ranges, found on a grid: 67 [19, 88]
  for grade and 44 [31, 138] for recovery.
- **Step time** is 1.0 ms (p95 2.0 ms) in the static and 0.7 ms (p95 1.6 ms) in the dynamic variant,
  simulation included; it depends on the machine.

## Limits

- **The controller can stall at the optimal density.** There ∂grade/∂ρ = 0, so Q alone
  cannot bring both outputs to their setpoints. The setpoint 65.4 % Fe and 75.5 % is
  the steady state of ρ = 1330, Q = 450. From ρ = 1300 it is reached without offset. From
  ρ = 1400 the grade error is still 0.9 % Fe after 100 steps in both variants; after 400 it is
  0.04 [0.01, 0.84] in the static and 0.39 [0.12, 0.91] in the dynamic variant. The correction
  removes an offset only where the Jacobian has full rank. A linearization cannot
  see that both directions of ρ lower the grade. Most of the delay comes from the size of R₀,
  though: see the same setpoint with nonlinear MPC in [`BASELINES.md`](BASELINES.md).
- **An unreachable setpoint leaves a compromise** weighted by Q, not the closest grade.
- The dynamic variant uses the nominal dead time and lag of the process. Errors in
  them are left to the sensitivity analysis.
