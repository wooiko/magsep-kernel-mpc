# Results

Six ways to control a wet magnetic separator were compared in simulation under a protocol fixed
in advance. This page explains the idea, shows what came out and says how far it can be trusted.
Every number is in [`results/TABLES.md`](results/TABLES.md) or
[`results/DIAGNOSTICS.md`](results/DIAGNOSTICS.md), both written by code. The rules are in
[`PROTOCOL.md`](PROTOCOL.md).

## In short

- **Kernel-based MPC did not beat a well-tuned PID.** `kmpc-dynamic-full` is worse than PID in 6 of
  10 scenarios, better in 1, and inconclusive in 3. Over the changed process parameters it is
  worse in 107 of 129 cases and better in 4.
- **Among the predictive methods it is competitive.** It is never worse than linear MPC, better in 4
  scenarios. Against nonlinear MPC it is better in 4 and worse in 2; against neural MPC, better
  in 2 and worse in 1.
- **Its strong point is bad readings.** With 21 % outliers it beats all three other predictive
  methods, and only equals adaptive PID.
- **Measurement noise is the main reason for the loss.** Without noise in the readings K-MPC is
  ahead of PID in setpoint steps and flow disturbances (exploratory check).
- **Of the adaptation, the sliding window and the outlier filter pay off.** The Gaussian process
  supervisor and the variable move penalty R(k) change next to nothing.

These are results for a simulated process whose parameters are partly assumptions, not for a plant.

## The idea

A drum separator turns ore pulp into iron concentrate. The operator wants two things at once: a
high **grade** (% Fe in the concentrate) and a high **recovery** (share of the iron that is not
lost). They are controlled with the pulp **density** and the pulp **flow**. Three things make this
hard:

- the grade has a maximum over the density, so the same move can help or harm;
- a change shows in the analyser only after minutes;
- the readings are noisy: one σ is 1.5 % Fe and 4.2 % of recovery.

**Predictive control (MPC)** uses a model to predict the outputs over the next steps and chooses the
moves that bring them closest to the setpoint within the limits. The methods differ in the model:

| Method | Model |
|---|---|
| `pid`, `adaptive-pid` | None in the control law: one loop per output; the second one updates its gains |
| `lmpc` | A plane |
| `nmpc` | The true form of the process with fitted coefficients, its best case |
| `neural-mpc` | A small neural network |
| `kmpc-...` | Kernel ridge regression: a smooth surface through 400 noisy samples |

The kernel model has an analytic gradient, so every step is a small quadratic program. **Adaptation**
adds a filter for bad readings, a sliding window that refits the model, and a supervisor that acts
where the model is uncertain.

## Main comparison

The measure is **E**, the tracking error of both outputs in % Fe (1 % Fe counts as 3.3 % of recovery;
smaller is better). Median over 30 seeds, the smallest of the six in bold:

| Scenario | What happens | K-MPC | PID | Adaptive PID | LMPC | NMPC | Neural | Input held |
|---|---|---|---|---|---|---|---|---|
| S1 | Noise only | 0.51 | **0.26** | 0.28 | 0.51 | 0.63 | 0.61 | 0.00 |
| S2 | Grade setpoint steps | 1.02 | 0.77 | **0.74** | 1.38 | 0.95 | 0.92 | 2.48 |
| S3 | Flow +100 m³/h | 0.91 | 0.64 | **0.63** | 0.88 | 0.79 | 0.79 | 2.06 |
| S4-down | Ore gets poorer | 2.94 | 2.58 | **2.57** | 3.64 | 3.32 | 3.01 | 2.56 |
| S4-up | Ore gets richer | 1.24 | 0.45 | **0.40** | 2.53 | 0.92 | 0.96 | 2.56 |
| S5-outliers | 50 outliers | 0.60 | **0.55** | 0.58 | 0.99 | 0.86 | 0.81 | 0.00 |
| S5-rare | 12 outliers | 0.52 | **0.36** | 0.39 | 0.61 | 0.67 | 0.65 | 0.00 |
| S5-stuck | Stuck readings | 0.67 | **0.33** | 0.35 | 0.56 | 0.85 | 0.83 | 0.00 |
| S6 | Outside the known region | 1.40 | 1.39 | 1.41 | 1.41 | **0.98** | 1.91 | 2.57 |
| ORE | Ore type changes | 2.04 | 2.76 | 2.93 | **1.91** | 2.74 | 2.13 | 1.16 |

![Paired differences between K-MPC and every baseline](results/figures/differences.png)

- **"Input held" is no method.** In S1 and S5 the run starts at its setpoint and nothing real
  happens, so doing nothing is perfect. These scenarios measure how much a controller is misled.
- **In S4-down and ORE doing nothing is as good as or better than every method.** The setpoint is out
  of reach there: in S4-down 65 % Fe cannot be reached in half of the steps. The win of K-MPC over
  PID in ORE means that it does less harm, not that it solves the problem.
- **PID breaks the 65 % Fe requirement more often in S2**: 12 % of the steps against 2 %. It
  is not told about the requirement, the predictive methods are. In the other scenarios the
  shares differ by at most 6 points.
- No run failed.

## What it looks like

Setpoint steps. K-MPC is closer to the upper setpoint than PID. At the lower one it stays near
66 % Fe, because the setpoint of 65 % is also the limit that it must not cross.

![S2, output of K-MPC and of every baseline](results/figures/trajectories-S2.png)

Flow disturbance. PID brings the recovery back to 80 %, K-MPC stays almost 2 % below it.

![S3](results/figures/trajectories-S3.png)

Change of ore. All methods lose grade. PID loses the most, and the predictive ones give up recovery.

![ORE](results/figures/trajectories-ORE.png)

More: [S4-down](results/figures/trajectories-S4-down.png),
[S6](results/figures/trajectories-S6.png).

## Why PID wins here

These checks were made **after** the results were known, on other seeds. They explain and decide
nothing.

1. **Noise.** The method corrects its predictions with the last reading as it is
   ([`CONTROL.md`](CONTROL.md)), so all the noise goes into the moves. Tuned PID loops average it
   with low gains. With readings free of noise and the tuning unchanged:

   | E with / without noise | S2 | S3 | S4-up |
   |---|---|---|---|
   | K-MPC | 0.95 / 0.48 | 1.01 / 0.53 | 1.23 / 0.18 |
   | PID | 0.75 / 0.63 | 0.64 / 0.58 | 0.44 / 0.15 |

2. **The 65 % Fe limit.** One σ of noise makes many readings look too poor, and the controller reacts.
   With the limit lowered to 60 % Fe, E of K-MPC falls from 0.95 to 0.68 in S2 and from 1.01 to 0.78
   in S3. The price in S2: 27 % of the steps below 65 % instead of 3 %.
3. **Not the tuning range.** Several predictive methods chose the largest recovery weight allowed. A
   larger one makes K-MPC worse, and helps LMPC and NMPC by at most 0.07.

A filter on the correction is the obvious next step. It is not part of the compared method and was
not tried, so nothing here says how much it would gain.

## Which parts of K-MPC matter

Exploratory, 95 % intervals.

| Part | Effect on E |
|---|---|
| Sliding window | With the dynamic predictor better in 7 of 10 scenarios, by up to 1.20; worse in S4-up. With the static one it helps only in S4-down |
| Outlier filter | Better in S5-outliers by 0.43–0.62 and, with smaller effects, in 4 other cases; with the static predictor worse in S3 by 0.20 |
| Supervisor, relative R(k) | No relevant difference in 19 of 20 cases, 1 inconclusive |
| Additive instead of relative R(k) | No relevant difference in 18 of 20 cases, 2 inconclusive |
| Lag and dead time in the prediction | With all parts of the adaptation better in S2, S3, S4-up and S6; without adaptation worse in 5 of 10 |

- **The filter** finds 78–81 % of the outliers. Of what it rejects, 87–88 % are outliers in
  S5-outliers and 64–66 % in S5-rare.
- **S7, the kernel bandwidth:** a factor of 0.7 to 1.3 moves the median E by at most 0.07. An error
  in it is harmless here, and a finer choice would bring nothing.

![Error against the bandwidth](results/figures/bandwidth.png)

- **Step time.** The median of K-MPC is 4.7 ms and the 95th percentile 61 ms, when the model and the
  filter are fitted again. PID needs 0.03 ms. All are far below the 60 s step.

## Do the conclusions hold for other parameters?

One parameter at a time was moved to the ends of its range, and all methods were tuned again.

![Verdict for every variant](results/figures/sensitivity.png)

- **Against PID:** in S2 and S3 K-MPC is never better, whatever the variant. In S4 the verdict is
  *reversed* by two assumptions: a recovery of 92 % at the operating point (S4-down) and a best
  density of 1350 kg/m³ with operation at 1400 (S4-up).
- **Lower noise narrows the gap**, in line with the check above: with a grade noise of 0.7 % Fe there
  is no relevant difference in S2 and an inconclusive one in S4-up. S3 and S4-down stay worse.
- **Against LMPC** K-MPC is better in 85 of 129 cases and worse in 13, all of them in S3 or with long
  stuck episodes.
- **Against NMPC and neural MPC there is no stable order.** Most verdicts depend on the parameters.
- *Robust* verdicts with a direction: worse than both PID methods with stuck readings; better than both and than
  NMPC when the ore changes; better than all three predictive baselines with many outliers. Each
  rests on two variants of the disturbance only.
- S1 and S6 have no variants. For the process parameters, S5 and ORE hold at nominal values only.

## Supplementary variant: coupled density and flow

Added before any result was seen ([`PROTOCOL.md`](PROTOCOL.md), amendment 1): the dead time depends on
the flow, and density and flow interact in the grade. The sizes of both effects are assumptions.

| Scenario | K-MPC | PID | Adaptive PID | LMPC | NMPC | Neural |
|---|---|---|---|---|---|---|
| S2 | 0.98 | 0.81 | 0.92 | 1.32 | 1.03 | 0.90 |
| S3 | 0.93 | 0.63 | 0.66 | 1.00 | 0.81 | 0.89 |
| S4-down | 2.99 | 2.59 | 2.53 | 4.31 | 3.63 | 2.76 |
| S4-up | 1.08 | 0.52 | 0.69 | 2.54 | 0.72 | 0.73 |

**18 of the 20 verdicts are those of the main comparison.** Adaptive PID in S2 becomes inconclusive,
and neural MPC in S4-down becomes better than K-MPC. A more coupled process did not bring out an
advantage of the kernel model.

## Limits

- **The process is a model.** Its operating point was set to 66 % Fe and 80 %, so agreement there
  proves nothing. Many coefficients have no source ([`PARAMETERS.md`](PARAMETERS.md)).
- **The map is smooth and nearly linear in recovery.** A flexible model has little to gain on it.
- **The training data are generous:** 400 steady states. At 12 min each, six time constants, that
  is 80 h of plant tests.
- **One measure decides.** E gives no credit for keeping 65 % Fe; hence the shares next to it.
- **The search was short.** 60 evaluations; the best scores of most methods still improved after 40.
- **Intervals describe seeds**, not the uncertainty of the model. Parameters were varied one at a
  time, so interactions between them are unknown.
- **Two supplementary parts were computed twice.** A file was added to the package while they
  waited, which made them stale by the rule of the runner. The second run gave the same numbers.

## Reproduce

```sh
uv run python reproduce.py     # everything; finished parts in results/ are reused
uv run python diagnostics.py   # the exploratory checks
```

Remove `results/parts` and `results/supplement` to compute all of it again: about 55 core-hours
(52 for the main part, by the logs of the run). The workflow *Experiment* does the main part on
16 machines.
