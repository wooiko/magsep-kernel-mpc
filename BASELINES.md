# Baseline methods

Code: [`pid.py`](src/magsep/pid.py) (PID and adaptive PID), [`models.py`](src/magsep/models.py)
(affine, grey-box and neural models), [`nmpc.py`](src/magsep/nmpc.py) (nonlinear MPC),
[`methods.py`](src/magsep/methods.py) (all methods and what is tuned in them) and
[`tuning.py`](src/magsep/tuning.py) (the search). Figures below are printed by
`uv run python -m magsep.baselines`, except where noted. They check the methods with their
starting values. They are not the comparison of methods, whose protocol is fixed separately.

## Methods

| Method | Model | Control law |
|---|---|---|
| `pid` | Polynomial, only for the loop gains and the best density | Two PID loops |
| `adaptive-pid` | The same, updated at every step | Two PID loops |
| `lmpc` | Affine | One QP per step |
| `nmpc` | Grey-box: the form of the process, fitted coefficients | QPs repeated to convergence |
| `neural-mpc` | One tanh layer, linear output | One QP per step |
| `kmpc-…` | Kernel ridge regression | One QP per step, see [`CONTROL.md`](CONTROL.md) and [`ADAPTATION.md`](ADAPTATION.md) |

**What is equal for all.** Every method is identified from the same 400 steady-state samples,
sees only the reading and the applied input, and runs behind the same actuator limits.
All predictive methods also share the objective, the horizons, the limits, the correction, and
the QP code. The predictive baselines include the nominal lag and dead time, like
`kmpc-dynamic`. LMPC and neural MPC differ from it only in the model, NMPC in the model and
the solution.

## Choices

### PID

- **Density controls the grade, flow controls the recovery.** The relative gain [1] of this pairing
  at Q = 400 is 0.97 at ρ = 1300 and 1.03 at 1500 (from the derivatives of the process map).
  At ρ = 1400 it is 0, because the grade has its maximum there. The opposite pairing would need
  200 m³/h of flow, or 14 % of recovery, for each 1 % Fe, and density cannot return that much.
- **The density loop works below the density of the highest grade.** The sign of its gain changes
  there, and one PID cannot serve both signs. The low side has the lower solids load. The upper
  limit of the loop is the maximum of a quadratic polynomial fitted to the samples:
  1400 [1395, 1410] kg/m³ in 30 data sets.
- **Dimensionless gains.** The tuned number is controller gain times process gain. The process gain of the
  density loop is the average slope over the low side, that of the flow loop the slope at the mean.
- **Starting values** are the SIMC rules [2] with the closed-loop time constant equal to the
  effective dead time θ = 120 + 60/2 = 150 s: gain T/(2θ) = 0.4, integral time min(T, 8θ) = 120 s,
  no derivative.
- **Position form.** The integral is limited to the input range and stops when the actuator could
  not follow. The derivative acts on the reading, filtered with Td/8.

### Adaptive PID

- **A self-tuning regulator**: recursive least squares updates the polynomial model, and both the
  loop gains and the density of the highest grade follow it. The integral keeps its value when a
  gain changes.
- **The covariance grows by a fixed amount per step** instead of by a factor. With exponential
  forgetting it would grow exponentially while the closed loop stays at one point [3]. The
  growth rate, `tracking`, is tuned.
- **Safeguards.** Process gains stay within a factor of 3 of their initial values and keep their sign, since the
  slope at the maximum is zero and its inverse is infinite.

### Predictive methods

- **Affine model by least squares over the whole range**, not a tangent at the operating point.
  There the grade does not depend on density at all, so the sign of the slope would be noise.
- **The grey-box model knows the form of the process**, but no coefficient. This is the best case
  for NMPC: a plant would not match the form exactly. Read its results with that in mind. It
  needs constant induction, so the three-input option is not available for it.
- **NMPC repeats linearization and QP** until the inputs change by less than 0.001 of a move limit,
  with a line search on the nonlinear objective. The solution is a local minimum.
- **The network is chosen like the kernel model**: units (4, 8, 16) and weight decay (0.01–100) by
  5-fold cross-validation on the same samples.

## Tuning

`tune(space, evaluate, budget, seed)` calls `evaluate` exactly `budget` times for every method.
The first call gets the starting values, half of the budget is a Latin hypercube over the whole
space, and the rest are random steps around the best point with a shrinking spread. The runs,
the score, the budget and the seeds are arguments: the protocol fixes them.

| Tuned | Range | Start |
|---|---|---|
| **Predictive methods, K-MPC included** | | |
| Factors of R₀, density and flow | 0.01–100 | 1 |
| Factor of the recovery weight | 0.1–10 | 1 |
| Horizon Np | 5–20 | 10 |
| **PID, for each loop** | | |
| Gain | 0.02–2 | 0.4 |
| Integral time, s | 30–3000 | 120 |
| Derivative time, s | 0–120 | 0 |
| **Adaptive PID, in addition** | | |
| Tracking | 0.0001–1 | 0.0016 |

- The same budget covers 4 numbers in the predictive methods, 6 in PID and 7 in adaptive PID, so
  the search is less dense for the PID methods.
- The start of tracking gives the offset a memory of √(400/0.0016) = 500 steps, the length of the
  window of K-MPC. The range is 2000–20 steps.
- Model selection uses only identification data and does not count as an evaluation.

## Checks

30 identification data sets (seeds 0–29), nominal ore; median [minimum, maximum].

| Error of the model to the true output, 100 test samples | Grade, % Fe | Recovery, % |
|---|---|---|
| Affine | 1.14 [1.07, 1.25] | 0.35 [0.23, 0.63] |
| Grey-box | 0.12 [0.05, 0.25] | 0.28 [0.10, 0.56] |
| Neural | 0.24 [0.16, 0.39] | 0.53 [0.29, 0.94] |
| Kernel | 0.19 [0.09, 0.35] | 0.45 [0.27, 0.80] |

Closed loop without noise, 400 steps, starting values:

| | Largest error after +100 m³/h of flow, % Fe; % | Largest error at a new setpoint from ρ = 1300 | Grade error from ρ = 1400 after 100 steps | The same after 400 |
|---|---|---|---|---|
| PID | 0.009; 0.0002 | 0; 0 | 0 | 0 |
| Adaptive PID | 0.013; 0.0001 | 0; 0 | 0 | 0 |
| LMPC | 0.002; 0.002 | 0.10; 0.09 | 0.85 [0.84, 0.89] | 0.52 [0.39, 0.72] |
| NMPC | 0.002; 0.002 | 0.002; 0.001 | 0.89 [0.88, 0.91] | 0.46 [0.29, 0.85] |
| Neural MPC | 0.003; 0.003 | 0.011; 0.009 | 0.90 [0.86, 0.94] | 0.49 [0.07, 0.94] |

- **Every method removes the offset**, and no input or move passes a hard limit by more than 6e-14.
- **The stall at the optimal density is mostly the move penalty.** NMPC, which sees the curvature,
  stalls there as K-MPC does. In single runs (seeds 0–2) with R₀ multiplied by 0.1, both
  reach the setpoint within 150 steps, and with 0.01 within 50.
- **Step time**, p50 and p95, simulation included, depends on the machine: PID 0.06 and 0.10 ms,
  adaptive PID 0.10 and 0.14, LMPC 1.5 and 1.7, NMPC 1.5 and 16, neural MPC 0.5 and 1.5.

## Limits

- PID never uses densities above the maximum. After a change of ore its fixed limit is wrong by the
  shift of the maximum; the adaptive one follows only as far as the closed-loop data show it.
- Neither PID method knows the 65 % Fe requirement. The predictive methods have it as a soft limit.
- NMPC finds a local solution. Starting the search also from density ramps up and down did not
  change the runs above noticeably (seeds 0–2), and took three searches instead of one.

## References

1. Bristol E. H. On a new measure of interaction for multivariable process control. IEEE Transactions
   on Automatic Control 11 (1966) 133–134.
2. Skogestad S. Simple analytic rules for model reduction and PID controller tuning. Journal of
   Process Control 13 (2003) 291–309, eqs. 10 and 23–30.
   https://web01.usn.no/~davidr/iia1117/control/theory/pensum/tuningshort.pdf
3. Stenlund B., Gustafsson F. Avoiding windup in recursive parameter estimation.
   https://people.isy.liu.se/rt/fredrik/reports/02reglermoteakf.pdf
