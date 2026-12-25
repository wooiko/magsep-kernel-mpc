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
value, range, source and status of each one. There is no process model,
controller or result yet.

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

## License

[MIT](LICENSE)
