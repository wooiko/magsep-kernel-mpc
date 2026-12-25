"""Process parameters, each carrying its origin and validation status.

Parameters live in TOML, one table per parameter. A number cannot be loaded
without a unit, a status and a source, so unverified values stay visible.
"""

import math
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any


class Status(StrEnum):
    """How far a parameter value has been checked."""

    UNVERIFIED = "unverified"  # initial candidate, not checked yet
    SOURCE = "source"  # confirmed by a cited source
    CALCULATION = "calculation"  # confirmed by a calculation
    ASSUMPTION = "assumption"  # no confirmation: a range for sensitivity analysis
    REPLACED = "replaced"  # the initial candidate was rejected; this value replaces it
    DESIGN = "design"  # a choice of this study, not a claim about the process


@dataclass(frozen=True, slots=True)
class Parameter:
    """A scalar parameter with an optional closed range [low, high]."""

    value: float
    unit: str
    status: Status
    source: str
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        for name in ("value", "low", "high"):
            number = getattr(self, name)
            if number is None and name != "value":
                continue
            if isinstance(number, bool) or not isinstance(number, int | float):
                raise ValueError(f"{name} must be a number, got {number!r}")
            if not math.isfinite(number):
                raise ValueError(f"{name} must be finite, got {number!r}")
        for name in ("unit", "source"):
            text = getattr(self, name)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if (self.low is None) != (self.high is None):
            raise ValueError("low and high must be given together")
        if self.low is not None and self.high is not None:
            if not self.low <= self.value <= self.high:
                raise ValueError(f"value {self.value} is outside [{self.low}, {self.high}]")
        elif self.status is Status.ASSUMPTION:
            raise ValueError("an assumption needs a range for the sensitivity analysis")


class Config(Mapping[str, Parameter]):
    """Read-only set of parameters, addressed by name."""

    def __init__(self, parameters: Mapping[str, Parameter]) -> None:
        self._parameters = MappingProxyType(dict(parameters))

    def __getitem__(self, name: str) -> Parameter:
        return self._parameters[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._parameters)

    def __len__(self) -> int:
        return len(self._parameters)

    def with_values(self, **values: float) -> "Config":
        """Copy with other values, checked against the ranges of the parameters."""
        changed = {name: replace(self[name], value=value) for name, value in values.items()}
        return Config({**self._parameters, **changed})

    def with_status(self, status: Status) -> list[str]:
        """Names of the parameters that have the given status."""
        return [name for name, parameter in self.items() if parameter.status is status]


def _parse(name: str, table: Any) -> Parameter:
    if not isinstance(table, dict):
        raise ValueError(f"{name}: expected a table, got {table!r}")
    try:
        return Parameter(**{**table, "status": Status(table["status"])})
    except KeyError as error:
        raise ValueError(f"{name}: missing field {error}") from error
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name}: {error}") from error


def load_config(path: Path | None = None) -> Config:
    """Load parameters from ``path``, or the packaged defaults when it is omitted."""
    source = files("magsep") / "data" / "parameters.toml" if path is None else path
    tables = tomllib.loads(source.read_text(encoding="utf-8"))
    return Config({name: _parse(name, table) for name, table in tables.items()})
