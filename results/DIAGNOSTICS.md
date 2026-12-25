# Exploratory checks

Written by `diagnostics.py` after the results were known; do not edit.

## Error with and without noise in the readings

Median E over 10 seeds (5000-5009), % Fe: with noise / without.

| Method | S1 | S2 | S3 | S4-up |
| --- | --- | --- | --- | --- |
| kmpc-dynamic-full | 0.51 / 0.00 | 0.95 / 0.48 | 1.01 / 0.53 | 1.23 / 0.18 |
| pid | 0.25 / 0.00 | 0.75 / 0.63 | 0.64 / 0.58 | 0.44 / 0.15 |
| adaptive-pid | 0.28 / 0.00 | 0.71 / 0.68 | 0.63 / 0.57 | 0.36 / 0.24 |
| lmpc | 0.53 / 0.00 | 1.37 / 1.31 | 0.92 / 0.57 | 2.53 / 2.54 |
| nmpc | 0.65 / 0.00 | 0.97 / 0.45 | 0.83 / 0.37 | 0.94 / 0.18 |
| neural-mpc | 0.65 / 0.00 | 0.91 / 0.36 | 0.76 / 0.37 | 0.94 / 0.54 |

## Lower soft limit of the grade

Median E, % Fe, and median share of steps below 65 % Fe, over the same seeds. The predictive methods know the limit of 65 % Fe; with 60 it hardly acts. Values of the tuning are kept.

| Method | Limit, % Fe | S1 | S2 | S3 | S4-up |
| --- | --- | --- | --- | --- | --- |
| kmpc-dynamic-full | 65 | 0.51 (0 %) | 0.95 (3 %) | 1.01 (0 %) | 1.23 (0 %) |
| kmpc-dynamic-full | 60 | 0.34 (0 %) | 0.68 (27 %) | 0.78 (0 %) | 0.93 (0 %) |
| lmpc | 65 | 0.53 (0 %) | 1.37 (0 %) | 0.92 (0 %) | 2.53 (0 %) |
| lmpc | 60 | 0.23 (0 %) | 1.33 (0 %) | 0.63 (0 %) | 2.52 (0 %) |
| nmpc | 65 | 0.65 (0 %) | 0.97 (2 %) | 0.83 (0 %) | 0.94 (0 %) |
| nmpc | 60 | 0.57 (0 %) | 0.68 (35 %) | 0.70 (0 %) | 0.85 (0 %) |
| neural-mpc | 65 | 0.65 (1 %) | 0.91 (7 %) | 0.76 (0 %) | 0.94 (0 %) |
| neural-mpc | 60 | 0.51 (0 %) | 0.71 (31 %) | 0.66 (0 %) | 0.89 (1 %) |

## Recovery weight beyond the tuning range

Mean E of the tuning runs, % Fe. The other tuned values are kept; the range of the tuning ended at 10. Values chosen for kmpc-dynamic-full are in TABLES.md.

| Method | x 3 | x 10 | x 30 | x 100 |
| --- | --- | --- | --- | --- |
| kmpc-dynamic-full | 0.888 | 0.759 | 0.786 | 0.811 |
| lmpc | 1.262 | 0.930 | 0.859 | 0.883 |
| nmpc | 0.980 | 0.814 | 0.796 | 0.855 |
| neural-mpc | 0.906 | 0.792 | 0.806 | 0.876 |
