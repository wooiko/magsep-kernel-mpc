# Adaptation of K-MPC

Code: [`adaptation.py`](src/magsep/adaptation.py). Figures below are printed by
`uv run python -m magsep.adaptation`, except where noted. They check the mechanisms. They are
not the comparison of methods, whose protocol is fixed separately.

## Method

Every step:

1. **SVR filter.** A reading is an anomaly if |y − f_SVR| > 2.5 σ on either output. It is kept
   from control and from the window. Five anomalies in a row are a jump of the process.
2. **Sliding window** of the last 500 accepted samples. It starts with the identification data.
   The KRR model and the SVR are fitted to it again after every 10 accepted readings.
3. **Gaussian process supervisor.** The variance of the KRR model, s² = 1 − kᵀ(K + λI)⁻¹k [1],
   is taken along the path around which the controller linearizes. Above θ₁ = λ the level is
   *caution*, above θ₂ = 3λ *fallback*. The level rises at once, and falls after five steps
   in a row below the threshold.
4. **Move penalty R(k)**, growing with s², in two forms:
   - relative: R₀ (1 + s²/θ₂), which doubles every element at θ₂;
   - additive: R₀ + (max diag R₀ / θ₂) s² I.

| Variant | Window | Filter | Supervisor and R(k) |
|---|---|---|---|
| `kmpc(...)` | | | |
| `"window"` | yes | | |
| `"filter"` | yes | yes | |
| `"full"` | yes | yes | relative |
| `"full-additive"` | yes | yes | additive |

Each works with the static and the dynamic predictor of [`CONTROL.md`](CONTROL.md).

## Choices

**Two ridges, one pair of thresholds.** The method sets θ₁ = λ* and θ₂ = 3λ* for one λ*, while
the outputs here have their own λ ([`IDENTIFICATION.md`](IDENTIFICATION.md)). The supervisor uses
r = maxⱼ s²ⱼ/λⱼ, where s²ⱼ is computed with λⱼ, and compares it with 1 and 3.

- *Meaning.* In a Gaussian process λ is the noise variance in the units of s². So at r = 1 the
  model is as uncertain as one reading, and at r = 3 the standard deviation of the difference
  between reading and model is √(1 + 3) = 2 times that of the noise. This holds for each output
  only with its own λ.
- *It is the same as one λ\* = min λⱼ.* s² is a concave function of λ, since each term
  −c²/(κ + λ) of its eigendecomposition is, and s² ≥ 0 at λ = 0. Hence s²/λ never grows with λ,
  and the output with the smallest λ always gives the maximum. A test checks this. With equal
  ridges the rule is exactly that of the method.
- *Alternatives.* The larger λ would hide that the more precise model has left its data. A mean
  of the two has no such meaning.

**Normalization and hyperparameters stay those of the identification.** In a steady closed loop
the spread of the window shrinks to noise. Normalizing by it would change the physical
width of the kernel and the meaning of λ, and with them the thresholds.

**A reading is paired with the lagged input.** With lag and dead time y(k) does not belong to
u(k−1). To first order in the change of the input it belongs to the input passed through
the same lag and dead time, so that pair goes to the filter and the window. In the static
variant the pair is (u(k−1), y(k)), consistent with its assumption of no dynamics.

**Filter.**
- σ is the leave-one-out RMSE of the initial model, which a plant has.
- C and ε of the SVR follow Cherkassky and Ma [2]: C = max(|ȳ + 3σ_y|, |ȳ − 3σ_y|),
  ε = 3σ √(ln n / n). The kernel is that of the KRR model, so there is nothing to tune.
- One anomalous output rejects both: recovery is calculated from the same assays.
- For a rejected reading the controller keeps its last correction e(k).
- With the supervisor, the limit is 2.5 σ √(1 + s²ⱼ/λⱼ), the standard deviation of a reading
  around an uncertain model. Otherwise the filter would reject good readings in a new
  region, where the SVR is wrong.

**Five steps for a jump.** The method allows 3–5. The chance of a run of anomalies caused by
noise and outliers alone is calculated from their distributions, taking the SVR as exact:

| Share of outliers | 3 in a row | 4 | 5 |
|---|---|---|---|
| 5 %, false jumps in 240 steps | 0.05 | 0.003 | 0.0002 |
| 21 %, false jumps in 240 steps | 1.25 | 0.23 | 0.04 |

With 50 outliers in 240 steps, three in a row would happen more than once per run.

**After a jump the old data move with it.** 500 old samples would outvote five new ones, and
every later reading would be rejected again. The median residual of the five
readings is added to all old outputs, so the window keeps the shape of the map and takes
the new level. The initial model gets the same shift.

**Actions of the supervisor.** The method gives thresholds but not all actions.
- R(k) follows s² continuously at every level.
- From *caution* on, the model is fitted at every accepted reading.
- In *fallback* the initial model replaces that of the window, if its own r is at most 3. It was
  identified over the whole range and may know a region that the window has forgotten.
- Five steps before a return exceed the dead time plus one time constant (4 steps), so the
  effect of the last move is visible by then.

**A new model gets a new past.** The dynamic predictor stores past model outputs. They are
recomputed from the last 60 inputs, otherwise a change of the model would look like a
disturbance. The model changes only at a step with an accepted reading, because the kept
correction belongs to the old model.

**The additive R(k) uses the maximum over the controlled inputs.** It adds the same number to
elements in different units. At θ₂ it doubles the penalty of density and multiplies that of
flow by 7.25 (R₀ = 1/20² and 1/50²).

## Checks

30 identification data sets (seeds 0–29), nominal ore, noise on, variant `"full"` unless
named; median [minimum, maximum]. "Theory" takes the SVR as exact.

| | Theory | Static | Dynamic |
|---|---|---|---|
| Rejected without faults, % | 2.3 | 3.1 [0.4, 5.8] | 2.1 [0, 4.2] |
| 50 outliers in 240 steps: recall, % | 80 | 80 [62, 90] | 80 [60, 90] |
| The same: precision, % | 90 | 88 [80, 98] | 91 [69, 100] |
| The same: false jumps per run, mean | 0.04 | 0 | 0.07 |
| Grade −6 % Fe at once: jump confirmed, share of runs | | 1 | 1 |
| The same: steps to confirm | | 10 [7, 30] | 11 [7, 30] |
| Grade −4 % Fe at once: jump confirmed within 80 steps | | 0.37 | 0.33 |
| The same with three anomalies instead of five | | 0.87 | 0.90 |

The recall cannot be 100 %: one outlier in five is smaller than the threshold. Theoretical
precision at 5 % of outliers is 65 %, because false alarms do not become fewer.

After 480 steps at one setpoint without disturbances most of the window is closed-loop data:

| | Window, static | Filter, static | Window, dynamic | Filter, dynamic |
|---|---|---|---|---|
| Error of ∂recovery/∂Q, % | −25 [−35, 2] | −17 [−32, 5] | −9 [−25, 18] | −9 [−20, 15] |
| Error of recovery at the operating point, % | 0.98 | 0.71 | 0.42 | 0.40 |

The error of the same derivative in the initial model is −1 [−16, 16] %.

Supervisor:

- Over the whole training range r of the initial model is at most 0.13 [0.09, 0.29], far
  below 1.
- With identification data only from ρ 1240–1385 and Q 200–400, r of the initial model at
  ρ = 1340, Q = 550 is 1.06 [0.22, 186]. The spread comes from the bandwidth and ridge that
  leave-one-out selects.
- When the setpoint goes to that point and back, the window learns the region on the way: the
  largest r of its model is 0.56 [0.11, 52] static and 0.38 [0.14, 39] dynamic. The level is
  normal at the end of all runs.

Step time is 4 ms, and 50 ms at a step with a refit (both variants, simulation included); it
depends on the machine.

## Limits

- **In the known range the supervisor hardly acts.** With r below 0.3 the penalty R(k) grows by
  less than 10 %, and `"full"` is almost the same as `"filter"`. Even outside the data at least
  half of the runs above never left the normal level.
- **Small jumps are not detected.** A change of ore from MX to Q lowers the grade by 1.2 % Fe at
  the operating point (`python -m magsep.process`), 0.8 σ. It is left to the
  correction and the window. At 2.7 σ (−4 % Fe) five anomalies in a row are found in a third of
  the runs; meanwhile the readings that are rejected are those that show the change best.
  Three in a row would find 9 of 10, at the price of false jumps when outliers are frequent.
- **The sliding window forgets.** Closed-loop data at one setpoint carry little information on
  the derivatives. In the static variant they are also biased, since its pairs ignore the
  dynamics.
- **Stuck readings are not detected** when their value is normal: the filter looks only at the
  distance to the model.

## References

1. Rasmussen C. E., Williams C. K. I. Gaussian Processes for Machine Learning. MIT Press, 2006,
   eq. 2.26. https://research.cs.wisc.edu/areas/ai/airg/gpchap2.pdf
2. Cherkassky V., Ma Y. Practical selection of SVM parameters and noise estimation for SVM
   regression. Neural Networks 17 (2004) 113–126, eqs. 13 and 17.
   https://members.cbio.mines-paristech.fr/~jvert/svn/bibli/local/Cherkassky2004Practical.pdf
