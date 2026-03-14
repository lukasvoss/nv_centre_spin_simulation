"""Pulse-sequence utilities for NV bath simulations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PulseSequence:
    name: str
    pulse_steps: tuple[int, ...]
    system_pulse: np.ndarray


def build_default_pi_pulse() -> np.ndarray:
    """Idealized pi pulse on the {|0>, |-1>} qubit subspace."""
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.complex128,
    )


def _pulse_times_for_sequence(name: str, t_max: float) -> list[float]:
    lowered = name.lower()
    if lowered == "ramsey":
        return []
    if lowered == "hahn":
        return [0.5 * t_max]
    if lowered.startswith("cpmg-"):
        count = int(lowered.split("-", maxsplit=1)[1])
        return [((2 * k - 1) / (2.0 * count)) * t_max for k in range(1, count + 1)]
    raise ValueError(f"Unsupported pulse sequence {name!r}.")


def build_pulse_sequence(
    name: str,
    *,
    t_max: float,
    dt: float,
    system_pulse: np.ndarray | None = None,
) -> PulseSequence:
    """Build a pulse schedule aligned to integer simulation steps."""
    n_steps = int(round(t_max / dt))
    steps: set[int] = set()
    for time in _pulse_times_for_sequence(name, t_max):
        step = int(round(time / dt))
        if 0 < step < n_steps:
            steps.add(step)
    return PulseSequence(
        name=name.lower(),
        pulse_steps=tuple(sorted(steps)),
        system_pulse=build_default_pi_pulse() if system_pulse is None else system_pulse,
    )

