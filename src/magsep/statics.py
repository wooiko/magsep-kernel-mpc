"""Steady-state characteristics of the separator: (B, rho, Q) -> (grade, recovery).

The forms and the origin of every coefficient are in PARAMETERS.md.
"""

import math
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from magsep.config import Config

Array = NDArray[np.float64]

ORES = ("M", "MX", "Q")
_ORE_COEFFICIENTS = (
    "grade_max",
    "grade_field_slope",
    "grade_field_midpoint",
    "optimal_density",
)


@dataclass(frozen=True, slots=True)
class StaticMap:
    """Steady-state characteristics of one ore type.

    Arguments of the methods broadcast. Units: T, kg/m^3, m^3/h; outputs in % Fe and %.
    """

    grade_min: float
    grade_max: float
    field_slope: float
    field_midpoint: float
    optimal_density: float
    density_curvature: float
    flow_slope: float
    recovery_max: float
    field_rate: float
    flow_scale: float
    density_slope: float
    nominal_density: float
    nominal_flow: float

    @classmethod
    def from_config(cls, config: Config, ore: str = "MX") -> Self:
        """Coefficients of an ore type; MX is the nominal ore."""
        if ore not in ORES:
            raise ValueError(f"unknown ore {ore!r}, expected one of {ORES}")
        prefix = "" if ore == "MX" else f"ore_{ore.lower()}_"
        grade_max, slope, midpoint, optimal_density = (
            config[prefix + name].value for name in _ORE_COEFFICIENTS
        )
        return cls(
            grade_min=config["grade_min"].value,
            grade_max=grade_max,
            field_slope=slope,
            field_midpoint=midpoint,
            optimal_density=optimal_density,
            density_curvature=config["grade_density_curvature"].value,
            flow_slope=config["grade_flow_slope"].value,
            recovery_max=config["recovery_max"].value,
            field_rate=config["recovery_field_rate"].value,
            flow_scale=config["recovery_flow_scale"].value,
            density_slope=config["recovery_density_slope"].value,
            nominal_density=config["pulp_density"].value,
            nominal_flow=config["feed_flow"].value,
        )

    def grade(self, field: ArrayLike, density: ArrayLike, flow: ArrayLike) -> Array:
        """Concentrate grade, % Fe."""
        b, rho, q = _arrays(field, density, flow)
        span = self.grade_max - self.grade_min
        return np.asarray(
            self.grade_min
            + span / (1 + np.exp(self.field_slope * (b - self.field_midpoint)))
            - self.density_curvature * (rho - self.optimal_density) ** 2
            - self.flow_slope * (q - self.nominal_flow)
        )

    def recovery(self, field: ArrayLike, density: ArrayLike, flow: ArrayLike) -> Array:
        """Fe recovery, %."""
        b, rho, q = _arrays(field, density, flow)
        return np.asarray(
            self.recovery_max
            * (1 + self.density_slope * (rho - self.nominal_density))
            * -np.expm1(-self.flow_scale / q)
            * -np.expm1(-self.field_rate * b)
        )

    def __call__(self, inputs: ArrayLike) -> Array:
        """Outputs (grade, recovery) for inputs (B, rho, Q) along the last axis."""
        u = np.asarray(inputs, dtype=np.float64)
        b, rho, q = u[..., 0], u[..., 1], u[..., 2]
        return np.stack([self.grade(b, rho, q), self.recovery(b, rho, q)], axis=-1)


def _arrays(*values: ArrayLike) -> tuple[Array, ...]:
    return tuple(np.asarray(value, dtype=np.float64) for value in values)


def recalibrate(config: Config) -> Config:
    """Solve the calculated coefficients again so that the operating point is kept.

    ``grade_field_midpoint`` and ``recovery_flow_scale`` are not free: they follow from
    the operating point and the other coefficients. Call this after changing any of
    those in a sensitivity analysis. Raises ValueError if no solution exists.
    """
    c = {name: parameter.value for name, parameter in config.items()}
    field, density, flow = c["magnetic_field"], c["pulp_density"], c["feed_flow"]
    peak = c["grade"] + c["grade_density_curvature"] * (density - c["optimal_density"]) ** 2
    if not c["grade_min"] < peak < c["grade_max"]:
        raise ValueError(f"no induction midpoint gives {c['grade']} % Fe at the operating point")
    ratio = (c["grade_max"] - peak) / (peak - c["grade_min"])
    midpoint = field - math.log(ratio) / c["grade_field_slope"]
    capture = c["recovery"] / (c["recovery_max"] * -math.expm1(-c["recovery_field_rate"] * field))
    if not 0 < capture < 1:
        raise ValueError(f"no flow scale gives {c['recovery']} % recovery at the operating point")
    return config.with_values(
        grade_field_midpoint=midpoint, recovery_flow_scale=-flow * math.log1p(-capture)
    )
