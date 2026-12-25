"""The process of MODEL.md with two couplings of density and flow.

1. Grade gets the term -cx (rho - rho_nom) (Q - Q_nom). The density of the highest grade then
   moves with the flow: rho_opt - cx (Q - Q_nom) / (2 c1).
2. The dead time is that of the analyser, which is constant, plus the time in which the actual
   flow moves the pulp volume of the line. The volume follows from the nominal dead time at the
   nominal flow. While the flow changes, the pulp at the analyser is the one that entered the
   line exactly one volume ago.

At the operating point both agree with the nominal process.
"""

import math
from dataclasses import dataclass, replace
from importlib.resources import files

import numpy as np
from numpy.typing import ArrayLike

from magsep.config import Config, load_config
from magsep.identification import Dataset
from magsep.process import Disturbances, Process, Sample, SolidsLoad, input_range
from magsep.protocol import S2_GRADES, S2_RECOVERY_MARGIN, S2_STEPS, Scenario, Setup
from magsep.statics import Array, StaticMap


@dataclass(frozen=True, slots=True)
class Coupling:
    interaction: float  # cx, % Fe/(kg/m^3 m^3/h)
    analyser_delay: float  # s

    @classmethod
    def load(cls) -> "Coupling":
        with_sources = files("magsep_supplement") / "parameters.toml"
        config = load_config(with_sources)  # type: ignore[arg-type]
        return cls(config["grade_density_flow_interaction"].value, config["analyser_delay"].value)


@dataclass(frozen=True, slots=True)
class CoupledMap:
    """Static map with the density-flow term in the grade."""

    base: StaticMap
    interaction: float

    def __call__(self, inputs: ArrayLike) -> Array:
        u = np.asarray(inputs, dtype=np.float64)
        outputs = self.base(u)
        outputs[..., 0] -= self.interaction * self.product(u[..., 1], u[..., 2])
        return outputs

    def product(self, density: ArrayLike, flow: ArrayLike) -> Array:
        rho, q = np.asarray(density), np.asarray(flow)
        return np.asarray((rho - self.base.nominal_density) * (q - self.base.nominal_flow))

    def optimal_density(self, flow: ArrayLike) -> Array:
        """Density of the highest grade at a flow."""
        shift = self.interaction * (np.asarray(flow) - self.base.nominal_flow)
        return np.asarray(self.base.optimal_density - shift / (2 * self.base.density_curvature))


@dataclass(frozen=True, slots=True, eq=False)
class _Held:
    """One step: the output starts at ``start`` and goes to ``target``."""

    start: Array
    target: Array
    flow: float  # actual, m^3/h


class CoupledProcess(Process):
    def __init__(
        self,
        config: Config,
        coupling: Coupling,
        disturbances: Disturbances,
        seed: int | np.random.SeedSequence,
        initial_input: ArrayLike | None = None,
    ) -> None:
        super().__init__(config, disturbances, seed, initial_input)
        self._coupled = {ore: CoupledMap(m, coupling.interaction) for ore, m in self._maps.items()}
        self._maps = self._coupled  # type: ignore[assignment]
        self._period = config["sampling_time"].value
        self._lag = config["time_constant"].value
        self._analyser_delay = coupling.analyser_delay
        transport = config["dead_time"].value - coupling.analyser_delay
        if transport < 0:
            raise ValueError("the analyser takes longer than the whole dead time")
        self._volume = transport * config["feed_flow"].value  # s m^3/h
        self._history: list[_Held] = []
        first = disturbances.ore[0] if len(disturbances) else "MX"
        self._output = self._limit(self._coupled[first](self._applied))
        self._first_output = self._output
        self._measured = self._output + self._noise[0]
        self.initial = self._sample(self._applied, self._output)

    def step(self, command: ArrayLike) -> Sample:
        k, d, start = self.step_index, self._disturbances, self._output
        sample = super().step(command)
        target = self._limit(self._coupled[d.ore[k]](sample.actual) + d.drift[k])
        self._history.append(_Held(start, target, float(sample.actual[2])))
        clean = self._output_at(self._entry_time((k + 1) * self._period - self._analyser_delay))
        if not d.stuck[k]:
            self._measured = self._measured + clean - sample.clean
        return replace(sample, clean=clean, measured=self._measured.copy())

    def _entry_time(self, time: float) -> float:
        """When the pulp that leaves the line at ``time`` entered it; negative: before the run."""
        volume = self._volume
        for j in range(min(len(self._history), math.ceil(time / self._period)) - 1, -1, -1):
            begin, flow = j * self._period, self._history[j].flow
            if volume <= flow * (time - begin):
                return time - volume / flow
            volume -= flow * (time - begin)
            time = begin
        return -1.0  # the output was constant before the run

    def _output_at(self, time: float) -> Array:
        if time <= 0:
            return self._first_output
        j = min(int(time // self._period), len(self._history) - 1)
        step = self._history[j]
        decay = math.exp(-(time - j * self._period) / self._lag)
        return np.asarray(step.target + (step.start - step.target) * decay)


# --- Scenarios of the protocol in this process


@dataclass(frozen=True, slots=True, eq=False)
class CoupledSetup:
    """Setup of the protocol with the coupled process and setpoints that it can hold."""

    base: Setup
    coupling: Coupling
    reference: Array

    def process(self) -> CoupledProcess:
        s = self.base
        entropy = np.random.SeedSequence(s.noise.entropy)
        return CoupledProcess(s.config, self.coupling, s.disturbances, entropy, s.initial_input)


def coupled_setup(
    scenario: Scenario, name: str, config: Config, coupling: Coupling, seed: int
) -> CoupledSetup:
    """Same disturbances, noise and rules for the setpoints as in the protocol."""
    base = scenario.setup(name, config, seed)
    reference = base.reference.copy()
    if name == "S2":
        reference[:, 1] = common_recovery(config, coupling) - S2_RECOVERY_MARGIN
        inside = slice(*S2_STEPS)
        assert set(reference[inside, 0]) == {S2_GRADES[1]}
    elif name == "T-setpoint":
        # The other steady state of the tuning run: density -60, flow +50.
        statics = CoupledMap(StaticMap.from_config(config), coupling.interaction)
        other = statics(base.initial_input + np.array([0.0, -60.0, 50.0]))
        moved = np.any(reference != reference[0], axis=1)
        reference[moved] = other
    return CoupledSetup(base, coupling, reference)


def common_recovery(config: Config, coupling: Coupling) -> float:
    """The rule of ``magsep.protocol.common_recovery`` for the grades of S2.

    The density of the highest grade depends on the flow here, so the side of low density is
    limited for each flow.
    """
    statics = CoupledMap(StaticMap.from_config(config), coupling.interaction)
    load, (low, high) = SolidsLoad(config), input_range(config)
    field = config["magnetic_field"].value
    density = np.linspace(low[1], high[1], 581)
    rated = np.minimum(high[2], [load.max_flow(rho) for rho in density])
    base = statics.base
    whole = base.recovery_max * (1 + base.density_slope * (density - base.nominal_density))
    whole = whole * -math.expm1(-base.field_rate * field)
    for recovery in np.arange(100.0, 50.0, -0.05):
        possible = recovery < whole
        flow = np.full_like(density, np.inf)
        flow[possible] = -base.flow_scale / np.log1p(-recovery / whole[possible])
        inside = (low[2] <= flow) & (flow <= rated)
        inside[inside] = density[inside] <= statics.optimal_density(flow[inside]) + 1e-9
        if not inside.any():
            continue
        points = np.column_stack([np.full(inside.sum(), field), density[inside], flow[inside]])
        grade = statics(points)[:, 0]
        if grade.min() <= min(S2_GRADES) and max(S2_GRADES) <= grade.max():
            return float(recovery)
    raise ValueError("no recovery allows both grades")


def coupled_training(scenario: Scenario, config: Config, coupling: Coupling, seed: int) -> Dataset:
    """The identification data of the protocol, sampled from the coupled process."""
    if scenario.data is not None:
        raise ValueError("only the nominal ore and the whole input range are supported")
    data = scenario.training(config, seed)
    statics = CoupledMap(StaticMap.from_config(config), coupling.interaction)
    change = np.zeros_like(data.clean)
    change[:, 0] = -coupling.interaction * statics.product(data.inputs[:, 1], data.inputs[:, 2])
    return Dataset(data.inputs, data.measured + change, data.clean + change)
