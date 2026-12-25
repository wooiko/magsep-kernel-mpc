# magsep-kernel-mpc

[![CI](https://github.com/wooiko/magsep-kernel-mpc/actions/workflows/ci.yml/badge.svg)](https://github.com/wooiko/magsep-kernel-mpc/actions/workflows/ci.yml)

How do different control systems behave on a wet magnetic separation process
when the process parameters are checked first?

The comparison covers PID, adaptive PID, linear MPC, nonlinear MPC,
neural MPC and kernel-based MPC (K-MPC), which predicts the process with kernel
ridge regression. K-MPC is one of the compared methods. Its advantage is not
assumed, and results are published as they come out.

## The idea

A magnetic drum pulls iron grains out of ore pulp. The grade of the concentrate and the share of iron
recovered are controlled with the density and the flow of the pulp, from noisy readings that come
minutes late. K-MPC learns a model of the process from data, predicts the next steps and chooses
the moves that bring both outputs to their setpoints.

![The separator and the control loop of K-MPC](results/figures/scheme.png)

## Results

**On this simulated process kernel-based MPC did not beat a well-tuned PID.** It was worse in 6 of 10
scenarios and better in 1. Among the predictive methods it was competitive, but their order
depends on the random seed of the tuning. It handled frequent outliers best of them. Noise that
enters its predictions unfiltered is the main reason for the loss to PID.

Each panel is a scenario. Points right of zero mean that K-MPC was worse than the method in the row:

![Paired differences between K-MPC and every baseline](results/figures/differences.png)

[`RESULTS.md`](RESULTS.md) explains the idea, the results, their limits and the plant tests that would
be needed. Nothing was tested on a plant. The parameters of the
process are partly assumptions, and the conclusions are tested over their ranges.

```sh
uv run python reproduce.py  # runs what is missing in results/ and writes tables and figures
```

## Documents

| File | Content |
|---|---|
| [`RESULTS.md`](RESULTS.md) | Idea, results, explanation, limits, plant tests needed |
| [`results/TABLES.md`](results/TABLES.md) | Every number of the comparison |
| [`results/VERIFICATION.md`](results/VERIFICATION.md), [`results/DIAGNOSTICS.md`](results/DIAGNOSTICS.md) | Checks made after the results were known |
| [`PARAMETERS.md`](PARAMETERS.md) | Value, range, source and status of every process parameter |
| [`MODEL.md`](MODEL.md) | Process model |
| [`IDENTIFICATION.md`](IDENTIFICATION.md) | Kernel ridge regression |
| [`CONTROL.md`](CONTROL.md), [`ADAPTATION.md`](ADAPTATION.md) | K-MPC and its adaptation |
| [`BASELINES.md`](BASELINES.md) | The other methods and the tuning with one budget |
| [`PROTOCOL.md`](PROTOCOL.md) | Scenarios, metrics, seeds and decision rule, fixed before the runs |

## Principles

- Every process parameter carries a unit, a source and a validation status.
  Unconfirmed parameters get a range, and conclusions are tested across it.
- Metrics, random seeds and tuning budgets are committed before the experiments run.
- All methods get the same tuning budget.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```sh
uv sync
uv run ruff check && uv run ruff format --check
uv run mypy
uv run pytest
```

## Configuration

Default parameters are in
[`src/magsep/data/parameters.toml`](src/magsep/data/parameters.toml):

```python
from magsep import Status, load_config

config = load_config()  # or load_config(Path("my_parameters.toml"))
config["time_constant"].value
config.with_status(Status.ASSUMPTION)
```

`uv run python -m magsep.validation` prints every calculated figure used in
`PARAMETERS.md`.

## Simulation

```python
from magsep import load_config
from magsep.process import Disturbances, Process

disturbances = Disturbances.none(steps=180).with_flow_step(start=60, size=100.0)
process = Process(load_config(), disturbances, seed=1)
sample = process.step([0.154, 1400.0, 420.0])  # B in T, density in kg/m^3, flow in m^3/h
sample.measured  # grade in % Fe, recovery in %
```

## Identification

```python
from magsep.identification import TRAINING_SAMPLES, identify, steady_state_data

data = steady_state_data(load_config(), seed=1)
model, chosen = identify(data[:TRAINING_SAMPLES])
model.predict([0.154, 1400.0, 420.0])  # grade in % Fe, recovery in %
model.jacobian([0.154, 1400.0, 420.0])  # rows: grade, recovery; columns: B, density, flow
```

## Control

```python
from magsep.kmpc import kmpc
from magsep.simulation import simulate

controller = kmpc(load_config(), model, dynamic=True)  # model from the previous example
process = Process(load_config(), Disturbances.none(steps=180), seed=1)
run = simulate(process, controller, reference=[66.0, 80.0])  # grade in % Fe, recovery in %
run.applied, run.measured  # one row per step
```

With adaptation:

```python
from magsep.adaptation import ADAPTATIONS, adaptive_kmpc

training = data[:TRAINING_SAMPLES]  # the samples to which the model was fitted
controller = adaptive_kmpc(load_config(), model, training, dynamic=True, parts=ADAPTATIONS["full"])
run = simulate(
    Process(load_config(), Disturbances.none(steps=180), seed=1), controller, [66.0, 80.0]
)
controller.steps[-1]  # what the filter and the supervisor did at the last step
```

## Methods and tuning

```python
from magsep.methods import METHODS
from magsep.tuning import tune

method = METHODS["nmpc"]  # also "pid", "adaptive-pid", "lmpc", "neural-mpc", "kmpc-dynamic", ...
build = method.prepare(load_config(), training)  # identifies the model once


def score(values):
    process = Process(load_config(), Disturbances.none(steps=60), seed=1)
    run = simulate(process, build(values), reference=[66.0, 80.0])
    return ((run.clean - run.reference) ** 2).mean()


tuning = tune(method.space, score, budget=10, seed=0)
controller = build(tuning.best)
```

## License

[MIT](LICENSE)
