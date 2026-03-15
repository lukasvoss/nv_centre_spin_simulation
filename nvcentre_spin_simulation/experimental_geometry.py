"""Support for loading experimental bath geometries."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .bath_geometry import BathConfiguration, compute_dipolar_tensor


def load_experimental_bath(
    filepath: str | Path,
    format: str = "csv",
    freq_unit_hz: float = 1e5,
) -> BathConfiguration:
    """Parse published geometry data (positions in Angstrom) to a BathConfiguration.

    CSV format: one row per spin, columns x, y, z (in Angstrom).
    """
    filepath = Path(filepath)
    if format == "csv":
        data = np.loadtxt(filepath, delimiter=",", ndmin=2)
        if data.shape[1] < 3:
            raise ValueError(f"CSV file must have at least 3 columns (x, y, z), got {data.shape[1]}.")
        positions = data[:, :3]
    else:
        raise ValueError(f"Unsupported format {format!r}. Use 'csv'.")
    return build_experimental_bath_config(positions, freq_unit_hz=freq_unit_hz)


def build_experimental_bath_config(
    positions_angstrom: np.ndarray,
    freq_unit_hz: float = 1e5,
) -> BathConfiguration:
    """Build a BathConfiguration from explicit positions in Angstrom."""
    positions = np.asarray(positions_angstrom, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must be (N, 3), got {positions.shape}.")
    n_bath = positions.shape[0]
    distances = np.linalg.norm(positions, axis=1)
    coupling_tensors = np.zeros((n_bath, 3, 3))
    for alpha in range(n_bath):
        coupling_tensors[alpha] = compute_dipolar_tensor(
            positions[alpha], freq_unit_hz=freq_unit_hz
        )
    return BathConfiguration(
        positions=positions,
        distances=distances,
        coupling_tensors=coupling_tensors,
        n_bath=n_bath,
    )
