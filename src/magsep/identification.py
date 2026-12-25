"""Identification of the static process model from noisy steady-state samples.

Choices and results are in IDENTIFICATION.md; ``python -m magsep.identification``
prints the figures quoted there.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np

from magsep.config import Config, load_config
from magsep.krr import KernelRidge, Selection, select
from magsep.process import INPUTS, input_range, noise_factor, output_limits
from magsep.statics import Array, StaticMap

SAMPLES = 500
TRAINING_SAMPLES = 400
BANDWIDTHS = np.geomspace(0.1, 5.0, 15)
RIDGES = np.geomspace(1e-4, 1.0, 15)
# Only to check in the report what the limits of the grid cost.
WIDE_BANDWIDTHS = np.geomspace(0.1, 50.0, 24)
WIDE_RIDGES = np.geomspace(1e-9, 10.0, 31)


@dataclass(frozen=True, slots=True, eq=False)
class Dataset:
    """Steady-state samples; ``clean`` is for evaluation only, a plant does not have it."""

    inputs: Array  # (B, rho, Q), shape (n, 3)
    measured: Array  # (grade, recovery) with noise, shape (n, 2)
    clean: Array  # without noise, shape (n, 2)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, rows: slice) -> Self:
        return type(self)(self.inputs[rows], self.measured[rows], self.clean[rows])


def steady_state_data(
    config: Config,
    seed: int | np.random.SeedSequence,
    ore: str = "MX",
    *,
    samples: int = SAMPLES,
) -> Dataset:
    """Samples with inputs uniform over their ranges.

    The induction is constant unless ``field_move_limit`` lets the controller move it.
    """
    input_rng, noise_rng = np.random.default_rng(seed).spawn(2)
    low, high = input_range(config)
    inputs = input_rng.uniform(low, high, (samples, len(INPUTS)))
    if config["field_move_limit"].value == 0:
        inputs[:, 0] = config["magnetic_field"].value
    clean = np.clip(StaticMap.from_config(config, ore)(inputs), *output_limits(config))
    noise = noise_rng.standard_normal((samples, 2)) @ noise_factor(config).T
    return Dataset(inputs, clean + noise, clean)


def identify(data: Dataset) -> tuple[KernelRidge, Selection]:
    """Choose the hyperparameters by leave-one-out and fit to all the given samples."""
    chosen = select(data.inputs, data.measured, BANDWIDTHS, RIDGES)
    model = KernelRidge.fit(data.inputs, data.measured, chosen.bandwidth, chosen.ridge)
    return model, chosen


def rmse(error: Array) -> Array:
    """Root mean square over the samples, one value per output."""
    return np.asarray(np.sqrt(np.mean(error**2, axis=0)))


def true_jacobian(config: Config, point: Array) -> Array:
    """Central differences of the static map, for comparison with the model."""
    statics = StaticMap.from_config(config)
    steps = np.diag(1e-4 * point)
    return np.stack(
        [(statics(point + h) - statics(point - h)) / (2 * h.sum()) for h in steps], axis=1
    )


def _hold_out_errors(data: Dataset, bandwidth: float, ridge: Array) -> Array:
    """LOO RMSE, then test RMSE to the true output, two values each."""
    training, test = data[:TRAINING_SAMPLES], data[TRAINING_SAMPLES:]
    model = KernelRidge.fit(training.inputs, training.measured, bandwidth, ridge)
    return np.concatenate([rmse(model.loo_errors), rmse(model.predict(test.inputs) - test.clean)])


def report(seeds: int = 30) -> str:
    """Figures quoted in IDENTIFICATION.md: spread over independent data sets."""
    config = load_config()
    point = np.array([config[name].value for name in INPUTS])
    rows, jacobians, shared, wide, edges = [], [], [], [], 0
    for seed in range(seeds):
        data = steady_state_data(config, seed)
        training, test = data[:TRAINING_SAMPLES], data[TRAINING_SAMPLES:]
        model, chosen = identify(training)
        prediction = model.predict(test.inputs)
        rows.append(
            np.concatenate(
                [
                    [model.bandwidth],
                    model.ridge,
                    rmse(model.loo_errors),
                    rmse(prediction - test.measured),
                    rmse(prediction - test.clean),
                    test.clean.std(axis=0),
                ]
            )
        )
        jacobians.append(model.jacobian(point)[:, 1:].ravel())
        edges += chosen.at_edge

        # Alternatives to two choices: one ridge for both outputs, and a wider grid.
        errors = _hold_out_errors(data, chosen.bandwidth, chosen.ridge)
        total = chosen.loo_mse.sum(axis=2)
        i, j = np.unravel_index(np.argmin(total), total.shape)
        shared.append(_hold_out_errors(data, BANDWIDTHS[i], RIDGES[j]) / errors)
        other = select(training.inputs, training.measured, WIDE_BANDWIDTHS, WIDE_RIDGES)
        wide.append(_hold_out_errors(data, other.bandwidth, other.ridge) / errors)

    names = ["bandwidth"] + [
        f"{name}, {output}"
        for name in ("ridge", "LOO RMSE", "test RMSE to measured", "test RMSE to true", "true std")
        for output in ("grade", "recovery")
    ]
    lines = [f"{seeds} data sets, median [quartiles]; grid edge selected in {edges}"]
    for name, column in zip(names, np.transpose(rows), strict=True):
        q1, median, q3 = np.quantile(column, [0.25, 0.5, 0.75])
        lines.append(f"{name}: {median:.3g} [{q1:.3g}, {q3:.3g}]")
    truth = true_jacobian(config, point)[:, 1:].ravel()
    derivatives = ("d grade/d rho", "d grade/d Q", "d recovery/d rho", "d recovery/d Q")
    for name, true, column in zip(derivatives, truth, np.transpose(jacobians), strict=True):
        q1, median, q3 = np.quantile(column, [0.25, 0.5, 0.75])
        line = f"{name} at the operating point: true {true:.2g}, model {median:.2g} "
        line += f"[{q1:.2g}, {q3:.2g}]"
        if not np.isclose(true, 0, atol=1e-9):
            line += f", same sign in {np.count_nonzero(column * true > 0)}"
        lines.append(line)
    for name, ratios in (("one ridge for both outputs", shared), ("wider grid", wide)):
        loo_grade, loo_recovery, grade, recovery = np.median(ratios, axis=0)
        lines.append(
            f"{name}, median ratio of errors to the chosen setup: LOO {loo_grade:.3f} grade, "
            f"{loo_recovery:.3f} recovery; to true {grade:.2f} grade, {recovery:.2f} recovery"
        )
    settling = config["dead_time"].value + 5 * config["time_constant"].value
    lines.append(
        f"one steady-state sample takes {settling / 60:.0f} min (dead time + 5 time constants), "
        f"{SAMPLES} samples {SAMPLES * settling / 3600:.0f} h"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
