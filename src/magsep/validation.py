"""Calculations behind the parameter statuses in PARAMETERS.md.

Inputs come from the packaged configuration or from the sources named there.
Run ``python -m magsep.validation`` to print every calculated figure.
"""

import math

from magsep.config import Config, load_config

WATER_DENSITY = 1000.0  # kg/m^3
MAGNETITE_DENSITY = 5170.0  # kg/m^3, handbook value
QUARTZ_DENSITY = 2650.0  # kg/m^3, handbook value
MAGNETITE_FE = 100 * 3 * 55.845 / (3 * 55.845 + 4 * 15.999)  # % Fe in pure Fe3O4

# GOST 10512-93, table 1, PBM 90/250
DRUM_LENGTH = 2.5  # m
DRUM_DIAMETER = 0.9  # m
RATED_SOLIDS = (100.0, 160.0)  # t/h per drum, feed 0-6 mm
ENVELOPE_WIDTH, ENVELOPE_HEIGHT = 2.1, 2.2  # m, overall machine dimensions

# Metso wet LIMS brochure, counter-current tank, finishing row, per metre of a 1.2 m drum
FINISHING_SOLIDS = (10.0, 60.0)  # t/h/m
FINISHING_FLOW = (100.0, 200.0)  # m^3/h/m
COUNTERCURRENT_SOLIDS_FRACTION = (0.25, 0.45)

MINUTES_PER_YEAR = 365.25 * 24 * 60


def solids_density(feed_grade: float) -> float:
    """Density of a magnetite-quartz mixture with the given % Fe, kg/m^3."""
    magnetite = feed_grade / MAGNETITE_FE
    return 1 / (magnetite / MAGNETITE_DENSITY + (1 - magnetite) / QUARTZ_DENSITY)


def solids_fraction(pulp_density: float, solid: float) -> float:
    """Mass fraction of solids in a pulp."""
    return solid * (pulp_density - WATER_DENSITY) / (pulp_density * (solid - WATER_DENSITY))


def density_at_fraction(fraction: float, solid: float) -> float:
    """Pulp density at a mass fraction of solids; inverse of solids_fraction."""
    return 1 / (fraction / solid + (1 - fraction) / WATER_DENSITY)


def solids_rate(flow: float, pulp_density: float, solid: float) -> float:
    """Dry solids carried by a pulp flow (m^3/h), t/h."""
    return flow * pulp_density * solids_fraction(pulp_density, solid) / 1000


def bath_volume_bound() -> float:
    """Upper bound on the pulp volume of one PBM 90/250 bath, m^3.

    The whole lower half of the machine envelope over the drum length, minus the
    submerged half of the drum. A real bath is smaller.
    """
    half_drum = math.pi * DRUM_DIAMETER**2 / 8
    return DRUM_LENGTH * (ENVELOPE_WIDTH * ENVELOPE_HEIGHT / 2 - half_drum)


def residence_time(volume: float, flow: float) -> float:
    """Mean residence time, s, for a volume in m^3 and a flow in m^3/h."""
    return 3600 * volume / flow


def tailings_grade(feed: float, concentrate: float, recovery: float) -> float:
    """Tailings % Fe from the two-product balance; recovery is a fraction."""
    concentrate_yield = recovery * feed / concentrate
    return feed * (1 - recovery) / (1 - concentrate_yield)


def recovery_noise(
    feed: float, concentrate: float, recovery: float, relative_error: float
) -> tuple[float, float]:
    """Noise of a recovery calculated from three assays with equal relative error.

    Recovery is b(a-t)/(a(b-t)). Returns its standard deviation in % and its
    correlation with the concentrate assay noise, both by linear propagation.
    """
    a, b = feed, concentrate
    t = tailings_grade(a, b, recovery)
    by_feed = b * t / (a**2 * (b - t)) * relative_error * a
    by_concentrate = -t * (a - t) / (a * (b - t) ** 2) * relative_error * b
    by_tailings = -b * (b - a) / (a * (b - t) ** 2) * relative_error * t
    total = math.hypot(by_feed, by_concentrate, by_tailings)
    return 100 * total, by_concentrate / total


def static_grade(config: Config, field: float, density: float, flow: float) -> float:
    """Concentrate % Fe of the nominal ore. Used to check the coefficients together."""
    c = {name: parameter.value for name, parameter in config.items()}
    span = c["grade_max"] - c["grade_min"]
    return (
        c["grade_min"]
        + span / (1 + math.exp(c["grade_field_slope"] * (field - c["grade_field_midpoint"])))
        - c["grade_density_curvature"] * (density - c["optimal_density"]) ** 2
        - c["grade_flow_slope"] * (flow - c["feed_flow"])
    )


def static_recovery(config: Config, field: float, density: float, flow: float) -> float:
    """Fe recovery, %, of the nominal ore. Used to check the coefficients together."""
    c = {name: parameter.value for name, parameter in config.items()}
    return (
        c["recovery_max"]
        * (1 + c["recovery_density_slope"] * (density - c["pulp_density"]))
        * (1 - math.exp(-c["recovery_flow_scale"] / flow))
        * (1 - math.exp(-c["recovery_field_rate"] * field))
    )


def report() -> str:
    """All calculated figures quoted in PARAMETERS.md."""
    config = load_config()
    c = {name: parameter.value for name, parameter in config.items()}
    solid = solids_density(c["feed_grade"])
    drums = c["drums_in_parallel"]
    b, rho, q = c["magnetic_field"], c["pulp_density"], c["feed_flow"]
    lines = [f"solids density: {solid:.0f} kg/m^3"]
    for flow, density in ((q, rho), (q + 100, rho), (600.0, 1600.0)):
        rate = solids_rate(flow, density, solid)
        lines.append(
            f"Q={flow:.0f} rho={density:.0f}: solids {rate:.0f} t/h, per drum {rate / drums:.0f}, "
            f"per drum metre {rate / drums / DRUM_LENGTH:.0f} t/h and "
            f"{flow / drums / DRUM_LENGTH:.0f} m^3/h"
        )
    limits = [density_at_fraction(x, solid) for x in COUNTERCURRENT_SOLIDS_FRACTION]
    lines.append(f"pulp density at 25 and 45 % solids: {limits[0]:.0f}, {limits[1]:.0f} kg/m^3")
    volume = bath_volume_bound()
    lines.append(
        f"bath volume below {volume:.1f} m^3, residence below "
        f"{residence_time(volume, q / drums):.0f} s ({drums:.0f} drums), "
        f"{residence_time(volume, q):.0f} s (one drum)"
    )
    relative = c["grade_noise_std"] / 66
    for error in (0.01, relative, 0.04):
        for feed in (36.0, c["feed_grade"]):
            noise, correlation = recovery_noise(feed, 66, 0.8, error)
            lines.append(
                f"assay error {100 * error:.1f} % rel., feed {feed:.0f} % Fe: "
                f"recovery noise {noise:.1f} %, correlation with grade noise {correlation:.2f}"
            )
    per_year = MINUTES_PER_YEAR / 1000
    lines.append(
        f"0.1 and 0.3 % per 1000 steps of 60 s: "
        f"{0.1 * per_year:.0f} and {0.3 * per_year:.0f} %/year"
    )
    lines.append(f"Fe in pure magnetite: {MAGNETITE_FE:.1f} %")
    for point in ((b, rho, q), (b, rho, q + 100), (b, 1240.0, q), (b, 1530.0, q), (b, rho, 200.0)):
        lines.append(
            f"B={point[0]} rho={point[1]:.0f} Q={point[2]:.0f}: "
            f"grade {static_grade(config, *point):.1f} %, "
            f"recovery {static_recovery(config, *point):.1f} %"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
