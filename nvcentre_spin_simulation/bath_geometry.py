"""Bath geometry: random 13C positions and dipolar coupling tensors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import dipolar_prefactor


@dataclass(frozen=True)
class BathConfiguration:
    positions: np.ndarray        # (N, 3) in Angstrom
    distances: np.ndarray        # (N,) in Angstrom
    coupling_tensors: np.ndarray  # (N, 3, 3) dipolar tensors in simulation units
    n_bath: int


def generate_bath_positions(
    n_bath: int, r_min: float, r_max: float, rng: np.random.Generator
) -> np.ndarray:
    """Generate uniformly distributed positions in a spherical shell.

    Radii are drawn from the r^2-weighted CDF via inverse transform sampling
    to ensure uniform volume distribution.
    """
    # Inverse CDF for uniform-in-volume: r = (r_min^3 + u*(r_max^3 - r_min^3))^(1/3)
    u = rng.uniform(0.0, 1.0, size=n_bath)
    r = (r_min**3 + u * (r_max**3 - r_min**3)) ** (1.0 / 3.0)

    cos_theta = rng.uniform(-1.0, 1.0, size=n_bath)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_bath)
    sin_theta = np.sqrt(1.0 - cos_theta**2)

    positions = np.zeros((n_bath, 3))
    positions[:, 0] = r * sin_theta * np.cos(phi)
    positions[:, 1] = r * sin_theta * np.sin(phi)
    positions[:, 2] = r * cos_theta
    return positions


def compute_dipolar_tensor(r_vec: np.ndarray, freq_unit_hz: float = 1e9) -> np.ndarray:
    """Compute the 3x3 traceless symmetric dipolar coupling tensor.

    T_{jk} = prefactor * (3 * r_hat_j * r_hat_k - delta_{jk})
    """
    r = np.linalg.norm(r_vec)
    r_hat = r_vec / r
    r_angstrom = r
    prefactor = dipolar_prefactor(r_angstrom, unit_freq_hz=freq_unit_hz)
    tensor = prefactor * (3.0 * np.outer(r_hat, r_hat) - np.eye(3))
    return tensor


def build_bath_configuration(
    n_bath: int,
    r_min: float,
    r_max: float,
    rng: np.random.Generator,
    freq_unit_hz: float = 1e9,
) -> BathConfiguration:
    """Build a complete bath configuration with positions and coupling tensors."""
    positions = generate_bath_positions(n_bath, r_min, r_max, rng)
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
