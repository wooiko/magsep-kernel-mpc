# Verification

Written by `verification.py` after the results were known; do not edit. Letters: B better, W worse, = no relevant difference, ? inconclusive, by the rule of [`PROTOCOL.md`](../PROTOCOL.md).

## Other seeds of the tuning search

Best tuning score, % Fe, with the same space, runs and budget of 60 evaluations. The comparison used the search seed 2000.

| Method | 2000 | 2001 | 2002 | 2003 |
| --- | --- | --- | --- | --- |
| kmpc-dynamic-full | 0.759 | 0.880 | 0.753 | 0.753 |
| pid | 0.599 | 0.597 | 0.591 | 0.592 |
| adaptive-pid | 0.571 | 0.610 | 0.575 | 0.579 |
| lmpc | 0.930 | 0.899 | 1.021 | 0.901 |
| nmpc | 0.814 | 0.844 | 0.847 | 0.796 |
| neural-mpc | 0.783 | 0.799 | 0.864 | 0.753 |
| kmpc-dynamic | 0.867 | 0.837 | 0.851 | 0.762 |

Median d = E(kmpc-dynamic-full) - E(baseline) and verdict, both tuned with the same search seed; evaluation seeds of the protocol.

| Baseline | Search | S1 | S2 | S3 | S4-down | S4-up | S5-outliers | S5-rare | S5-stuck | S6 | ORE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pid | 2000 | +0.25 W | +0.23 W | +0.27 W | +0.35 W | +0.77 W | +0.05 ? | +0.19 ? | +0.31 W | +0.01 ? | -0.71 B |
| pid | 2001 | +0.23 W | +0.61 W | +0.44 W | +0.39 W | +2.00 W | +0.05 ? | +0.15 ? | +0.21 W | +0.27 W | -0.11 ? |
| pid | 2002 | +0.20 W | +0.26 W | +0.31 W | +0.38 W | +0.84 W | +0.06 ? | +0.14 ? | +0.25 W | +0.16 ? | -0.64 B |
| pid | 2003 | +0.29 W | +0.24 W | +0.12 ? | +0.33 W | +0.91 W | +0.10 ? | +0.19 W | +0.35 W | -0.40 B | -0.31 B |
| adaptive-pid | 2000 | +0.21 W | +0.26 W | +0.25 W | +0.36 W | +0.85 W | +0.04 = | +0.15 ? | +0.28 W | -0.01 ? | -0.87 B |
| adaptive-pid | 2001 | +0.16 ? | +0.60 W | +0.45 W | +0.37 W | +1.97 W | -0.14 ? | +0.06 ? | +0.13 ? | +0.31 W | -0.53 B |
| adaptive-pid | 2002 | +0.14 ? | +0.30 W | +0.31 W | +0.32 W | +0.88 W | -0.08 ? | +0.05 ? | +0.16 ? | +0.18 ? | -1.40 B |
| adaptive-pid | 2003 | +0.23 W | +0.30 W | +0.14 W | +0.31 W | +0.91 W | +0.00 ? | +0.11 ? | +0.26 W | -0.24 B | -0.78 B |
| lmpc | 2000 | -0.01 = | -0.37 B | +0.04 ? | -0.67 B | -1.30 B | -0.39 B | -0.09 ? | +0.09 ? | -0.01 ? | +0.14 ? |
| lmpc | 2001 | +0.05 = | -0.00 = | +0.26 W | -0.17 ? | -0.12 ? | -0.48 B | -0.11 ? | +0.04 ? | +0.29 W | +1.04 W |
| lmpc | 2002 | +0.10 ? | -1.02 B | -1.16 B | -0.79 B | -1.29 B | -0.42 B | -0.01 ? | +0.21 W | -0.68 B | +0.26 W |
| lmpc | 2003 | +0.11 ? | -0.31 B | -0.10 ? | -0.23 B | -1.21 B | -0.41 B | -0.03 ? | +0.17 W | -0.52 B | +0.88 W |
| nmpc | 2000 | -0.14 ? | +0.04 = | +0.17 ? | -0.41 B | +0.32 W | -0.25 B | -0.14 ? | -0.19 B | +0.40 W | -0.70 B |
| nmpc | 2001 | +0.03 ? | -0.22 B | -0.85 B | -0.66 B | +1.81 W | -0.58 B | -0.16 ? | -0.06 ? | -0.61 B | +0.10 ? |
| nmpc | 2002 | -0.03 = | -0.24 B | -0.77 B | -0.47 B | +0.61 W | -0.74 B | -0.15 ? | -0.03 = | -0.50 B | -0.27 B |
| nmpc | 2003 | -0.14 B | +0.16 W | +0.05 ? | -0.44 B | +0.41 W | -0.27 B | -0.16 B | -0.19 B | +0.14 ? | -0.37 B |
| neural-mpc | 2000 | -0.10 ? | +0.10 ? | +0.14 ? | -0.05 ? | +0.32 W | -0.20 B | -0.12 ? | -0.19 B | -0.41 ? | -0.16 ? |
| neural-mpc | 2001 | -0.07 ? | +0.28 W | +0.42 W | +0.03 ? | +1.46 W | -0.25 B | -0.12 ? | -0.18 ? | +0.00 ? | +0.08 ? |
| neural-mpc | 2002 | -0.01 = | -0.43 B | -0.91 B | -0.55 B | +0.68 W | -0.74 B | -0.18 ? | +0.06 = | -0.87 B | -0.17 ? |
| neural-mpc | 2003 | -0.08 ? | +0.18 W | +0.11 ? | -0.01 ? | +0.39 W | -0.17 ? | -0.13 ? | -0.14 ? | -0.66 B | +0.09 ? |

## Parts of the adaptation with equal tuned values

All with the values chosen for kmpc-dynamic-full; 95 % intervals. In the ablation of TABLES.md every variant has its own values.

| Pair | S1 | S2 | S3 | S4-down | S4-up | S5-outliers | S5-rare | S5-stuck | S6 | ORE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dynamic-window against dynamic | +0.00 = | -0.00 = | -0.01 = | -0.02 = | +0.13 ? | +0.00 = | +0.01 = | -0.00 = | -0.02 = | +0.04 ? |
| dynamic-filter against dynamic-window | -0.04 = | +0.01 = | +0.13 ? | -0.01 = | +0.10 ? | -0.29 B | -0.13 ? | -0.02 = | +0.02 = | -0.08 ? |
| dynamic-full against dynamic-filter | -0.00 = | +0.00 = | +0.00 = | -0.00 = | +0.00 = | -0.00 = | -0.00 = | -0.00 = | -0.00 = | +0.00 = |
| dynamic-full against dynamic | -0.03 = | -0.01 = | +0.10 ? | -0.06 ? | +0.31 W | -0.31 B | -0.12 ? | -0.01 = | -0.02 ? | -0.01 ? |

## Where the noise acts

Median E of kmpc-dynamic-full, % Fe, over 10 seeds (5000-5009). The reading goes to the correction of the predictions and to the adaptation (filter, window); each gets it with or without noise.

| Correction | Adaptation | S2 | S3 | S4-up |
| --- | --- | --- | --- | --- |
| noise | noise | 0.95 | 1.01 | 1.23 |
| clean | noise | 0.48 | 0.53 | 0.17 |
| noise | clean | 0.94 | 0.81 | 1.09 |
| clean | clean | 0.48 | 0.53 | 0.18 |
| clean, soft limit 60 % Fe | clean | 0.48 | 0.53 | 0.18 |

## Values at a limit of the tuning range

Tuning score, % Fe, beyond the range; the other tuned values are kept. The recovery weight is in DIAGNOSTICS.md.

| Method | Value | Chosen | Score | Beyond the range |
| --- | --- | --- | --- | --- |
| pid | grade_derivative_time | 120 | 0.599 | 240: 0.617; 480: 0.624 |
| adaptive-pid | tracking | 0.0001 | 0.571 | 1e-05: 0.571; 0: 0.615 |
| lmpc | density_move_factor | 100 | 0.930 | 1000: 0.930 |

## Tuning in the changed processes

Tuning score of kmpc-dynamic-full, % Fe, in every variant that was tuned again: with the values found there and with the nominal ones. A lower score of the nominal values shows that the search in the variant missed better values.

| Variant | Own values | Nominal values | Own - nominal |
| --- | --- | --- | --- |
| dead_time=60 | 0.752 | 0.757 | -0.004 |
| dead_time=180 | 0.761 | 0.769 | -0.008 |
| time_constant=30 | 0.763 | 0.790 | -0.027 |
| time_constant=480 | 0.702 | 0.756 | -0.054 |
| grade_noise_std=0.7 | 0.556 | 0.582 | -0.025 |
| grade_noise_std=2.6 | 0.980 | 1.054 | -0.074 |
| recovery_noise_std=0.5 | 0.641 | 0.632 | +0.009 |
| recovery_noise_std=7.4 | 0.833 | 0.918 | -0.085 |
| noise_correlation=0 | 0.724 | 0.753 | -0.029 |
| density_move_limit=10 | 0.771 | 0.856 | -0.085 |
| density_move_limit=40 | 0.718 | 0.775 | -0.056 |
| flow_move_limit=25 | 0.725 | 0.785 | -0.060 |
| flow_move_limit=100 | 0.862 | 0.771 | +0.091 |
| grade_density_curvature=5e-05 | 0.785 | 0.802 | -0.017 |
| grade_density_curvature=0.0004 | 0.828 | 0.834 | -0.005 |
| grade_flow_slope=-0.01 | 0.778 | 0.822 | -0.044 |
| grade_flow_slope=0.01 | 0.793 | 0.808 | -0.015 |
| recovery_density_slope=-0.0005 | 0.625 | 0.764 | -0.139 |
| recovery_density_slope=0.0005 | 0.748 | 0.841 | -0.093 |
| recovery=74 | 0.862 | 0.747 | +0.115 |
| recovery=92 | 0.561 | 0.829 | -0.268 |
| optimal_density=1350, pulp_density=1400 | 0.673 | 0.665 | +0.008 |
| optimal_density=1350, pulp_density=1350 | 0.740 | 0.746 | -0.006 |
| optimal_density=1450, pulp_density=1400 | 0.841 | 1.043 | -0.202 |
| optimal_density=1450, pulp_density=1450 | 0.726 | 0.802 | -0.077 |

## Neural MPC on another machine

The same code, data and tuned values as in the comparison, computed again in another environment. The fit of the network is iterative and depends on rounding.

| Scenario | E before | E again | Seeds that differ by more than 0.01 | Median d before | Median d again |
| --- | --- | --- | --- | --- | --- |
| S1 | 0.61 | 0.60 | 6/30 | -0.10 ? | -0.09 ? |
| S2 | 0.92 | 0.90 | 9/30 | +0.10 ? | +0.10 ? |
| S3 | 0.79 | 0.79 | 6/30 | +0.14 ? | +0.14 ? |
| S4-down | 3.01 | 3.01 | 10/30 | -0.05 ? | -0.05 ? |
| S4-up | 0.96 | 0.96 | 4/30 | +0.32 W | +0.31 W |
| S5-outliers | 0.81 | 0.81 | 10/30 | -0.20 B | -0.20 B |
| S5-rare | 0.65 | 0.66 | 8/30 | -0.12 ? | -0.14 ? |
| S5-stuck | 0.83 | 0.84 | 8/30 | -0.19 B | -0.18 B |
| S6 | 1.91 | 1.87 | 6/30 | -0.41 ? | -0.32 ? |
| ORE | 2.13 | 2.13 | 10/30 | -0.16 ? | -0.13 ? |
