"""Closed-loop simulation of a controller and the process."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from magsep.process import Process
from magsep.statics import Array


class Controller(Protocol):
    """What every compared controller implements; it sees nothing else of the process."""

    def command(self, measured: Array, applied: Array, reference: Array) -> Array:
        """Next input from the last reading, the last applied input and the setpoint."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Trajectory:
    """Closed-loop run, one row per step; row k is the state at the end of step k."""

    reference: Array  # setpoint used at the start of step k
    applied: Array
    output: Array  # before the dead time
    clean: Array  # reading without noise and faults
    measured: Array


def simulate(
    process: Process,
    controller: Controller,
    reference: ArrayLike,
    *,
    noisy: bool = True,
    after_step: Callable[[], None] | None = None,
) -> Trajectory:
    """Run to the end of the process. ``reference`` is one setpoint or one per step.

    With ``noisy`` false the controller gets the reading without noise and faults, which is
    for checking a controller only. ``after_step`` is called after every step.
    """
    references = np.broadcast_to(np.asarray(reference, dtype=np.float64), (len(process), 2))
    sample, samples = process.initial, []
    for setpoint in references:
        reading = sample.measured if noisy else sample.clean
        command = controller.command(reading, sample.applied, setpoint)
        sample = process.step(command)
        samples.append(sample)
        if after_step is not None:
            after_step()
    return Trajectory(
        reference=references.copy(),
        applied=np.array([s.applied for s in samples]),
        output=np.array([s.output for s in samples]),
        clean=np.array([s.clean for s in samples]),
        measured=np.array([s.measured for s in samples]),
    )
