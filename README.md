# magsep-kernel-mpc

[![CI](https://github.com/wooiko/magsep-kernel-mpc/actions/workflows/ci.yml/badge.svg)](https://github.com/wooiko/magsep-kernel-mpc/actions/workflows/ci.yml)

How do different control systems behave on a wet magnetic separation process
when the process parameters are checked first?

The planned comparison covers PID, adaptive PID, linear MPC, nonlinear MPC,
neural MPC and kernel-based MPC (K-MPC), which predicts the process with kernel
ridge regression. K-MPC is one of the compared methods. Its advantage is not
assumed, and results are published as they come out.

## Status

The process parameters are checked: [`PARAMETERS.md`](PARAMETERS.md) gives the
value, range, source and status of each one. The process model is ready and
described in [`MODEL.md`](MODEL.md). The kernel ridge regression that K-MPC will use for
prediction is described in [`IDENTIFICATION.md`](IDENTIFICATION.md). K-MPC itself is
described in [`CONTROL.md`](CONTROL.md) and its adaptation in
[`ADAPTATION.md`](ADAPTATION.md). The baseline methods and the tuning, which gives
every method the same budget, are described in [`BASELINES.md`](BASELINES.md).
[`PROTOCOL.md`](PROTOCOL.md) fixes the scenarios, metrics, seeds, budgets and the decision
rule. The comparison itself has not been run yet.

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
