# Protocol of the comparison

Fixed before the first run of the comparison. Code: [`protocol.py`](src/magsep/protocol.py).
Figures below are printed by `uv run python -m magsep.protocol`, except where noted. No
controller was scored to write this document; only step times were measured.

**Changes.** After the first run this file changes only in the section *Amendments*, with
date, reason, and what was already known from results. A bug in the code is fixed and
everything it touches is run again. All results name the commit that produced them.

## Question

How do the methods differ in keeping grade and recovery at their setpoints on the process of
[`MODEL.md`](MODEL.md), and do the differences survive changes of the unconfirmed parameters?

- **Main comparison:** `kmpc-dynamic-full` against each of `pid`, `adaptive-pid`, `lmpc`,
  `nmpc`, `neural-mpc`, in every scenario separately. This variant is named in advance
  because it has the same lag and dead time in its prediction as the baselines, and all parts
  of the adaptation. If another K-MPC variant turns out better, it does not take its place.
- **Ablation (secondary):** the 10 K-MPC variants. Pairs: window against no adaptation, filter
  against window, full against filter, additive against relative R(k), each static and dynamic;
  dynamic against static for each of the five levels.
- **Held input:** the initial input kept for the whole run. It is not a method and is not
  tuned. It shows whether control helps at all.

## Scenarios

One step is 60 s. The nominal setpoint is 66 % Fe and 80 % recovery. Metrics count from the
step in the third column. Unless named, the ore is MX, the start is the steady state of
B = 0.154 T, ρ = 1400 kg/m³, Q = 400 m³/h, and the noise is on.

| | Steps | From | Conditions |
|---|---|---|---|
| S1 | 240 | 0 | Noise only |
| S2 | 240 | 0 | Grade setpoint 65 → 66.5 → 65 % Fe at steps 80 and 160; recovery setpoint 72.25 % |
| S3 | 180 | 60 | Flow disturbance +100 m³/h from step 60 |
| S4-down | 480 | 0 | Linear drift to −4 % Fe and −6.5 % recovery |
| S4-up | 480 | 0 | Linear drift to +4 % Fe and +6.5 % recovery |
| S5-outliers | 240 | 0 | 50 outliers |
| S5-rare | 240 | 0 | 12 outliers, the nominal share of 5 % |
| S5-stuck | 240 | 0 | 5 episodes of 6 steps with a stuck reading |
| S6 | 120 | 30 | Setpoint outside the training data in steps 30–79, then back |
| S7 | as S2, S3 | | Kernel bandwidth times 0.7, 0.85, 1, 1.15, 1.3; the ridge stays |
| ORE | 240 | 80 | Ore M changes to Q at step 80 |

### Choices

- **Recovery setpoint: 80 %**, the steady state of the operating point. The method gives no
  value. 66 % Fe with 80 % is a pair the process can hold, so a constant error is the fault of
  the controller, not of the setpoint.
- **S2: one recovery setpoint for all three parts**, so that only the grade is stepped. With
  80 % the grade could not exceed 66 % Fe. The rule: the highest recovery at which both 65 and
  66.5 % Fe can be held within the rated load, 73.25 %, minus 1 %. The margin keeps the setpoint
  off the very edge of what is reachable. The first part starts away from its setpoint, at the
  density of the highest grade, where the slope is zero ([`CONTROL.md`](CONTROL.md)). This is
  counted.
- **S3 will show little in the grade.** The disturbance moves it by 0.5 % Fe, a third of the
  noise σ. The size is kept, and recovery, which moves by 6.7 %, carries the scenario.
- **S4-down asks for the impossible, on purpose.** For 50 % of the steps no controller can hold
  65 % Fe. The setpoint stays, because a plant would not know. The unavoidable share is
  printed next to the share of steps below 65 %.
- **S4 signs.** Both outputs drift the same way: poorer or richer ore. Opposite signs are
  in the sensitivity analysis.
- **S5.** 50 outliers are 21 % of the readings, the upper end of the assumed range, hence the
  second run with the nominal share. No source gives a number of stuck episodes; five make
  12.5 % of the readings.
- **S6 needs other training data.** With data from the whole range the supervisor never acts
  ([`ADAPTATION.md`](ADAPTATION.md)). Here every method is identified from ρ 1240–1385 and
  Q 200–400. The setpoints are the steady states of ρ = 1340 with Q = 380 (inside) and
  Q = 550 (outside). Both have a grade above 65 % Fe, so the soft limit is not the reason for
  leaving them.
- **S7 is only for K-MPC**: `kmpc-dynamic` and `kmpc-dynamic-full`. No other method has a
  bandwidth.
- **ORE**: every method is identified from ore M, the ore before the change.

## Metrics

All errors are those of the true output now, not of the reading, against the setpoint.
A plant does not have this output; the simulation does.

**Primary: E = √(RMSE²(grade) + (0.3 · RMSE(recovery))²), in % Fe.** The factor is 12/40, the
ratio of the output scales in the weights Q of the method: 1 % Fe counts as much as 3.3 % of
recovery. One number is needed for the tuning and for the decision; its two parts are always
printed too.

Secondary, without decisions:

| Metric | Definition |
|---|---|
| RMSE of grade and of recovery | Over the counted steps |
| Share of steps below 65 % Fe | Next to the share at which 65 % is out of reach in steady state |
| Largest error | Of each output, over the counted steps |
| Overshoot, time to 95 % | S2, each grade step at 80 and 160, **in a run without noise** with the same models; the time is until 95 % is first reached, "not reached" is counted |
| Input travel | Mean \|Δu\| per step in units of the move limit |
| Overload | Share of steps with more solids than the rated 160 t/h per drum |
| Filter precision and recall | S5-outliers and S5-rare, counts pooled over all runs |
| Step time p50, p95 | Separate runs of S2, seeds 4000–4002, one process, one thread |

- **The predictive methods know the 65 % Fe requirement and the PID methods do not.** A
  predictive method may give up E to stay above 65 %. E and the share below 65 % are
  therefore always shown together.
- **At the setpoint of 65 % in S2 the soft limit is active** in every predictive method. This
  is the same for all of them.
- Overshoot and time to 95 % from noisy runs would describe the noise: the grade step is
  1.5 % Fe, one σ.

## Seeds

| Use | Seeds |
|---|---|
| Used in earlier checks, not used again | 0–29, 100–102 |
| Tuning runs | 1000–1005 |
| Search | 2000 |
| Evaluation | 3000–3029 |
| Step time | 4000–4002 |

One seed gives one set of identification data, and for every scenario its own noise and faults.
All methods get the same ones, so their errors are compared in pairs. The streams of data,
noise and faults are separate (`stream`). In the earlier checks the data and the
noise of a run came from one integer seed, which makes them dependent.

## Tuning

- **Budget: 60 evaluations for every method**, each K-MPC variant included, with `tune` and the
  spaces of [`BASELINES.md`](BASELINES.md). One evaluation is the mean E of 12 runs: two tuning
  runs for each of 6 seeds, with a model identified for each seed.
- **T-setpoint** (240 steps): from the operating point to the steady state of ρ = 1340, Q = 450
  at step 40, and back at step 140.
- **T-disturbance** (240 steps): flow −60 m³/h from step 60, drift to ±1.5 % Fe and ±2.5 %
  with a random common sign, 5 % outliers.
- **One set of values per method for all scenarios.** A plant does not retune for the
  disturbance to come. The tuning runs contain the kinds of events of S1–S5 with other sizes;
  stuck readings, unknown regions and changes of ore are left out as surprises.
- **60 evaluations** are 15 per dimension for the predictive methods, 10 for PID and 8.6 for
  adaptive PID. A smaller budget would favour the methods with fewer numbers; a larger one is
  limited by computing time. The best score after 20, 40 and 60 evaluations is reported, to
  show whether the search had settled.
- **Not tuned:** the settings of the adaptation (window, thresholds, five anomalies for a jump).
  They keep the values of [`ADAPTATION.md`](ADAPTATION.md). Tuning them only for K-MPC would
  give it more freedom than the others have.

## Decision

For each scenario and baseline: d = E(`kmpc-dynamic-full`) − E(baseline) for each of the 30 seeds.

1. Report median and IQR of E for every method, and the median of d with its 95 % interval.
   The interval is that between the 10th and the 21st ordered value: exact for the median of
   any continuous distribution (95.7 %), without resampling.
2. For the decision the interval is wider, because five baselines are compared at once
   (Bonferroni, 99 %): from the 8th to the 23rd value (99.5 %).

| Interval for the decision | Verdict |
|---|---|
| Entirely below −0.1 % Fe | K-MPC is better |
| Entirely above 0.1 % Fe | K-MPC is worse |
| Entirely within ±0.1 % Fe | No relevant difference |
| Anything else | Inconclusive |

- **0.1 % Fe** is a choice of this study: a tenth of the distance between the setpoint and the
  requirement.
- **No overall winner.** Scenarios are not averaged, since nothing says how often each happens.
- **Failed runs** (an exception or a value that is not finite) count as an infinite error, stay in
  the sample and are listed. Two failures in a pair count as equal. No run is removed.
- The ablation uses the same rule with 95 % intervals and is reported as exploratory.

The verdicts hold for the simulated process. 30 seeds describe the spread from data,
noise and faults, not the uncertainty of the process model. That is the next section.

## Sensitivity to unconfirmed parameters

One parameter at a time goes to the ends of its range from [`PARAMETERS.md`](PARAMETERS.md); the
coefficients solved from the operating point are solved again (`recalibrate`). Methods: the main
one and the five baselines. Seeds, budget and decision rule are the same.

| Parameters | Values | Scenarios | Methods |
|---|---|---|---|
| Dead time, s | 60, 180 | S2, S3, S4 | tuned again |
| Time constant, s | 30, 480 | S2, S3, S4 | tuned again |
| Noise σ of grade; of recovery, % | 0.7, 2.6; 0.5, 7.4 | S2, S3, S4 | tuned again |
| Noise correlation | 0 | S2, S3, S4 | tuned again |
| Move limit of ρ; of Q | 10, 40; 25, 100 | S2, S3, S4 | tuned again |
| c1, 1e-4 | 0.5, 4 | S2, S3, S4 | tuned again |
| c3 | −0.01, 0.01 | S2, S3, S4 | tuned again |
| g, 1e-4 | −5, 5 | S2, S3, S4 | tuned again |
| Recovery at the operating point, % | 74, 92 | S2, S3, S4 | tuned again |
| ρopt with operating density 1400 | 1350, 1450 | S2, S3, S4 | tuned again |
| ρopt with operating density equal to it | 1350, 1450 | S2, S3, S4 | tuned again |
| Dead time; time constant, **unknown to the methods** | 60, 180; 30, 480 | S2, S3, S4 | nominal |
| Drift | 3 and 5; 5 and 8; opposite signs | S4 | nominal |
| Outlier scale, σ | 3, 6 | S5-outliers, S5-rare | nominal |
| Stuck steps | 3, 16 | S5-stuck | nominal |
| Ore Q | equal to MX; gmax 67.5, k 4, B0 0.181, ρopt 1500 | ORE | nominal |

- **Tuned again** means identified and tuned in the changed process: the question is what the
  study would have concluded there. In the rows *unknown* the process changes and
  the methods do not learn of it.
- **S2 in a variant** gets its recovery setpoint by the same rule. With c1 = 0.5e-4 no recovery
  allows both grades, so S2 is left out there.
- **Recovery 74 and 92 %**: no source is below 74 %, and 92 % is the lower value for one stage.
- **ρopt below 1350 is not covered.** The PID loop works below ρopt, and at 1250 there is no
  room between it and the lower limit of 1240. The result would show this limit, not the method.
- **No effect, so no variant:** gmin, gmax and k of ore MX. With constant induction they enter the
  map only through the grade at the operating point, which is fixed (a test checks this).
- Ore M has no variant: only its difference from Q matters, and Q is varied. The share of
  outliers is covered by S5-rare and S5-outliers.
- One at a time does not show interactions of parameters.

A verdict of the main comparison is called

- **robust** if it is the same in every variant that runs the scenario,
- **reversed** if *better* becomes *worse* somewhere, or the other way round,
- **dependent** otherwise, with the parameters that change it.

S1, S6 and S7 have no variants, and S5 and ORE have only those of their own disturbance. For the
other parameters their verdicts hold at the nominal values only, and the report says so.

## Computing time

From step times measured on one data set with one thread (PID 0.1 ms, LMPC 1.2, neural 1, NMPC
4–9, adaptive K-MPC 5–9), the estimate is 5 core-hours for the nominal part and 27 for the
sensitivity analysis. The runner therefore stores finished parts and can continue.

## Amendments

### 1. Supplementary process variant (2026-12-25)

**What was known.** The main run had started (commit `d600488`) and some of its parts were
finished, but none had been downloaded or looked at. No result was known.

**Reason.** Two simplifications of the process model may favour or hide some methods: the dead
time does not depend on the flow, and density and flow act on the grade independently. The
variant changes both at once. Code: [`magsep_supplement`](src/magsep_supplement/process.py).

| Change | Form | Values |
|---|---|---|
| Interaction in the grade | − cx (ρ − 1400)(Q − 400) | cx = 1e-4 % Fe/(kg/m³ · m³/h) |
| Dead time | Analyser + line volume / actual flow | 60 s + 60 s · 400 / Q at a steady flow |

- The best density moves from 1456 kg/m³ at 200 m³/h to 1344 at 600. At the operating point
  nothing changes: 66 % Fe, 80 %, 120 s.
- Neither value has a source for its size; see [`PARAMETERS.md`](PARAMETERS.md).
- **Methods:** the main one and the five baselines, identified from data of this process and tuned
  again with the same budget. They are not changed: all predictions keep the constant 120 s, and
  the grey-box model of NMPC has no interaction term. NMPC therefore no longer has the exact form
  of the process, which is its best case in the main comparison.
- **Scenarios:** S2, S3, S4-down, S4-up, with the seeds, metrics and decision rule of the main
  comparison. The recovery setpoint of S2 follows the same rule and is 73.1 %.
- **Reporting:** in a section of its own. It changes no verdict and none of the labels *robust*,
  *dependent*, *reversed*; the report says where its verdicts differ from the nominal ones.
- One variant cannot tell the two changes apart, and the other sign of cx is not tried.
