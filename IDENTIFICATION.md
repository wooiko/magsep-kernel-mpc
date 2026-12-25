# Identification of the static model

Code: [`krr.py`](src/magsep/krr.py) and [`identification.py`](src/magsep/identification.py).
Figures below are printed by `uv run python -m magsep.identification`.

## Method

Two kernel ridge regressions, for grade and recovery, over the inputs (B, ρ, Q), with the
RBF kernel k(z, z') = exp(−‖z − z'‖² / (2σ²)) on z-scored inputs and outputs. They share the
Gram matrix K, and α = (K + λI)⁻¹y for each output.

- **Leave-one-out errors** are analytic: eᵢ = (yᵢ − f(uᵢ)) / (1 − Hᵢᵢ) with H = K(K + λI)⁻¹.
  The code uses the equal form eᵢ = αᵢ / [(K + λI)⁻¹]ᵢᵢ, which avoids dividing two small
  numbers at small λ. The normalization is that of the whole training set and is not
  recomputed without sample i. Tests compare the errors with refitting without each sample.
- **Jacobian** is analytic: ∂f/∂z = −(1/σ²) Σ αᵢ k(zᵢ, z)(z − zᵢ), then scaled to physical
  units. Tests compare it with central differences.
- **Hyperparameters** minimize the LOO mean square, summed over the normalized outputs, on a
  logarithmic grid of 15 × 15 points: σ from 0.1 to 5, λ from 1e-4 to 1.

## Choices

- **Each output has its own λ, σ is common.** Sharing K requires a common σ but not a common
  λ, and the signal-to-noise ratios of the outputs differ. One common λ gives nearly the same
  LOO error (ratio 1.000 and 1.002) and a 10 % larger error to the true recovery.
- **Data are steady-state samples**, 400 for training and 100 for testing, with ρ and Q
  uniform over their whole ranges, because the controller may go anywhere in them. The
  ranges include points above the rated solids load. Noise has the covariance of the
  analyser model.
- **B is constant in the data**, since the magnets are fixed. The model then drops B: its
  derivative is zero and another value of B is rejected. With `field_move_limit` above zero
  the data cover the range of B.
- **Errors are reported against the reading and against the true output.** Only the first
  is available on a plant. The second is used for evaluation, never for selection.

## Accuracy

30 independent data sets (seeds 0–29), nominal ore; median [quartiles].

| | Grade, % Fe | Recovery, % |
|---|---|---|
| λ | 0.01 [0.0052, 0.017] | 0.27 [0.14, 0.27] |
| LOO RMSE | 1.51 [1.48, 1.54] | 4.21 [4.12, 4.39] |
| Test RMSE to the reading | 1.45 [1.42, 1.55] | 4.20 [3.94, 4.39] |
| Test RMSE to the true output | 0.19 [0.15, 0.23] | 0.45 [0.39, 0.55] |
| Standard deviation of the true output | 1.35 | 7.86 |

The error to the reading is the noise itself (σ 1.5 and 4.2).

| Derivative at the operating point | True | Model |
|---|---|---|
| ∂grade/∂ρ, % Fe/(kg/m³) | 0 | −0.00002 [−0.0012, 0.0008] |
| ∂grade/∂Q, % Fe/(m³/h) | 0.005 | 0.0049 [0.0043, 0.0057] |
| ∂recovery/∂ρ, %/(kg/m³) | 0.016 | 0.018 [0.015, 0.019] |
| ∂recovery/∂Q, %/(m³/h) | −0.070 | −0.069 [−0.070, −0.068] |

The three non-zero derivatives have the right sign in all 30 sets.

## Limits

- **σ usually ends at the upper edge of the grid.** A grid edge is selected in 24 of 30 sets;
  the median and both quartiles of σ are 5. The static map is smooth, so a wide kernel fits
  it. A grid up to σ = 50 with λ from 1e-9 to 10 changes the LOO error by 0.2 % or less; the
  error to the truth falls by 5 % for grade and 9 % for recovery. The original grid is kept:
  the LOO criterion, the only one a plant has, hardly tells the two apart.
- **500 steady-state samples are optimistic.** At 12 min each (dead time plus five time
  constants) they take 100 h of tests over the whole input range, with constant ore.
- The model is static and knows one ore type. Dynamics, drift and ore changes are left to the
  controller and its adaptation.
