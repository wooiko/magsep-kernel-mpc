"""All compared methods behind one interface: identify from data, then build from values.

``METHODS[name].prepare(config, data)`` identifies the model of the method once and returns a
function that builds a new controller from tuned values. The values tried first are the
starting point of the method. Choices are in BASELINES.md.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from magsep.adaptation import ADAPTATIONS, Parts, adaptive_kmpc
from magsep.config import Config, load_config
from magsep.identification import Dataset, identify
from magsep.kmpc import VARIANTS, kmpc, make_predictor
from magsep.krr import KernelRidge
from magsep.models import Affine, GreyBox, identify_neural
from magsep.mpc import Limits, PredictiveController, Settings, StaticModel
from magsep.nmpc import NonlinearController
from magsep.pid import LoopModel, PidController, PidSettings
from magsep.simulation import Controller
from magsep.tuning import Parameter, Values

Builder = Callable[[Values], Controller]

LOOP_NAMES = ("grade", "recovery")


@dataclass(frozen=True, slots=True)
class Method:
    """A compared method and what is tuned in it."""

    space: tuple[Parameter, ...]
    prepare: Callable[[Config, Dataset], Builder]

    def defaults(self) -> dict[str, float]:
        return {p.name: p.default for p in self.space}


def _mpc_space() -> tuple[Parameter, ...]:
    """The same for every predictive method."""
    start = Settings()
    return (
        Parameter("density_move_factor", 0.01, 100.0, 1.0, log=True),
        Parameter("flow_move_factor", 0.01, 100.0, 1.0, log=True),
        Parameter("recovery_weight_factor", 0.1, 10.0, 1.0, log=True),
        Parameter("horizon", 5, 20, start.horizon, integer=True),
    )


def mpc_settings(values: Values) -> Settings:
    """Settings of a predictive controller; the factors multiply R0 and the recovery weight."""
    return Settings(
        horizon=int(values["horizon"]),
        output_weight=Settings().output_weight * np.array([1.0, values["recovery_weight_factor"]]),
        move_factor=np.array([1.0, values["density_move_factor"], values["flow_move_factor"]]),
    )


def _pid_space(config: Config, *, adaptive: bool) -> tuple[Parameter, ...]:
    start = _simc(config)
    space = []
    for i, loop in enumerate(LOOP_NAMES):
        space += [
            Parameter(f"{loop}_gain", 0.02, 2.0, float(start.gain[i]), log=True),
            Parameter(
                f"{loop}_integral_time", 30.0, 3000.0, float(start.integral_time[i]), log=True
            ),
            Parameter(f"{loop}_derivative_time", 0.0, 120.0, float(start.derivative_time[i])),
        ]
    if adaptive:
        # In steady state the memory of the offset is sqrt(n / tracking) steps for n samples:
        # the start is the 500 steps of the sliding window, the range is 2000 ... 20 steps.
        space.append(Parameter("tracking", 1e-4, 1.0, 1.6e-3, log=True))
    return tuple(space)


def pid_settings(values: Values) -> PidSettings:
    return PidSettings(
        *(
            np.array([values[f"{loop}_{name}"] for loop in LOOP_NAMES])
            for name in ("gain", "integral_time", "derivative_time")
        )
    )


def _simc(config: Config) -> PidSettings:
    return PidSettings.simc(
        config["dead_time"].value, config["time_constant"].value, config["sampling_time"].value
    )


def _prepare_pid(config: Config, data: Dataset) -> Builder:
    model, limits = LoopModel.fit(data), Limits.from_config(config)

    def build(values: Values) -> Controller:
        return PidController(
            model,
            limits,
            pid_settings(values),
            config["sampling_time"].value,
            tracking=values.get("tracking", 0.0),
            input_lag=make_predictor(config, dynamic=True),
        )

    return build


def _prepare_mpc(
    fit: Callable[[Dataset], StaticModel],
    controller: type[PredictiveController] = PredictiveController,
) -> Callable[[Config, Dataset], Builder]:
    """MPC with lag and dead time in the prediction."""

    def prepare(config: Config, data: Dataset) -> Builder:
        model, limits = fit(data), Limits.from_config(config)

        def build(values: Values) -> Controller:
            predictor = make_predictor(config, dynamic=True)
            return controller(model, predictor, limits, mpc_settings(values))

        return build

    return prepare


def _prepare_kmpc(
    dynamic: bool, parts: Parts | None, bandwidth_factor: float = 1.0
) -> Callable[[Config, Dataset], Builder]:
    def prepare(config: Config, data: Dataset) -> Builder:
        model, chosen = identify(data)
        if bandwidth_factor != 1.0:
            model = KernelRidge.fit(
                data.inputs, data.measured, bandwidth_factor * chosen.bandwidth, chosen.ridge
            )

        def build(values: Values) -> Controller:
            settings = mpc_settings(values)
            if parts is None:
                return kmpc(config, model, dynamic=dynamic, settings=settings)
            return adaptive_kmpc(
                config, model, data, dynamic=dynamic, parts=parts, settings=settings
            )

        return build

    return prepare


BASELINES = {
    "pid": Method(_pid_space(load_config(), adaptive=False), _prepare_pid),
    "adaptive-pid": Method(_pid_space(load_config(), adaptive=True), _prepare_pid),
    "lmpc": Method(_mpc_space(), _prepare_mpc(Affine.fit)),
    "nmpc": Method(_mpc_space(), _prepare_mpc(GreyBox.fit, NonlinearController)),
    "neural-mpc": Method(_mpc_space(), _prepare_mpc(lambda data: identify_neural(data)[0])),
}

KERNEL_METHODS = {
    f"kmpc-{variant}" + (f"-{name}" if name else ""): Method(
        _mpc_space(), _prepare_kmpc(dynamic, parts)
    )
    for variant, dynamic in VARIANTS.items()
    for name, parts in (("", None), *ADAPTATIONS.items())
}

METHODS = BASELINES | KERNEL_METHODS


def with_bandwidth(name: str, factor: float) -> Method:
    """A dynamic K-MPC method whose bandwidth is changed after its choice; the ridge stays."""
    parts = {"kmpc-dynamic": None, "kmpc-dynamic-full": ADAPTATIONS["full"]}[name]
    return Method(_mpc_space(), _prepare_kmpc(True, parts, factor))
