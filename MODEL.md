# Process model

Code: [`statics.py`](src/magsep/statics.py) and [`process.py`](src/magsep/process.py).
Coefficients and their sources: [`PARAMETERS.md`](PARAMETERS.md). Figures below are printed by
`uv run python -m magsep.process`, except where noted.

Inputs are induction B, pulp density ρ and total pulp flow Q of two parallel drums. Outputs
are concentrate grade and Fe recovery. One step is 60 s.

## Signal path

1. **Actuators.** The command is limited by the move limits, then by the input ranges. This is
   done in the process, so the limits are the same for every controller. The move limit of B is
   zero: B stays at 0.154 T. Set `field_move_limit` above zero for the three-input option.
2. **Flow disturbance** is added after the actuator. The controller does not see it.
3. **Static map** of the current ore type, in the forms given in `PARAMETERS.md`.
4. **Drift** is added to the steady-state outputs, because it stands for a change of ore.
5. **Physical limits.** Grade stays between the feed grade and pure magnetite, recovery between
   0 and 100 %.
6. **First-order lag** on each output, with one time constant, solved exactly for inputs held
   over a step.
7. **Dead time**, also exact when it is not a whole number of steps. With 120 s, a move made at
   the start of step k first shows in the reading at the end of step k + 2.
8. **Noise and faults.** Gaussian noise, correlated between the outputs. An outlier adds a second
   draw with the same correlation and a larger standard deviation, since both readings come from
   the same assays. A stuck sensor repeats its last reading on both outputs.

`Sample` gives the output now (`output`), the delayed reading without noise and faults (`clean`)
and the reading itself (`measured`). Controllers may use only `measured` and `applied`.

All random numbers are drawn before the run. Controllers compared with one seed get the same
noise and faults, whatever they do.

## Choices

- **Solids load is reported, not limited.** `Sample.drum_load` and `overloaded` compare it with
  the rated 160 t/h per drum. No source was found for what happens above the rating, so the
  model adds no penalty. `SolidsLoad.max_flow` gives the limit as a function of ρ: 614 m³/h at
  1400 kg/m³ and 463 m³/h at 1530 kg/m³.
- **Ore types share the recovery coefficients.** Nothing was found to tell them apart.
- **Sensitivity analysis.** B0 and Qs are solved from the operating point. After changing another
  coefficient, `recalibrate` solves them again. It fails when ρopt is far from the operating
  density (at 1250 against 1400 kg/m³); then move the operating density too.

## Behaviour that matters for the experiments

| Ore | Grade at the operating point, % Fe | Reachable grade, % Fe |
|---|---|---|
| M | 66.06 | 59.7–67.5 |
| MX | 66.00 | 60.4–67.0 |
| Q | 64.83 | 56.3–66.1 |

The reachable range is for B = 0.154 T, steady state, within the rated load and the input ranges.

- **A grade of 68 % Fe cannot be reached** with fixed magnets at the nominal coefficients. The
  highest value for the nominal ore is 67.0 %. The strongest flow effect in the range of c3
  brings it to 68.0 %, exactly at the edge.
- **A flow disturbance of +100 m³/h moves the grade by only +0.5 % Fe**, a third of the noise σ of
  1.5 %. Recovery falls by 6.7 %, against a noise σ of 4.2 %.
- **A downward drift of 3 % Fe or more takes the nominal ore below 65 % Fe** whatever the
  controller does: the highest reachable grade is then 64.0 %.
