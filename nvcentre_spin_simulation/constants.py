"""Physical constants for NV-centre and 13C bath simulations."""

from __future__ import annotations

import numpy as np

# Vacuum permeability (T^2 m^3 / J)
MU_0 = 1.25663706212e-6

# Reduced Planck constant (J s)
HBAR_SI = 1.054571817e-34

# Electron gyromagnetic ratio (rad/s/T)
GAMMA_E = 1.76085963023e11

# 13C nuclear gyromagnetic ratio (rad/s/T)
GAMMA_13C = 6.728284e7

# NV zero-field splitting (GHz)
D_ZFS_GHZ = 2.87

# Natural abundance of 13C
C13_ABUNDANCE = 0.0107

# Unit conversion
ANGSTROM_TO_METER = 1e-10


def dipolar_prefactor_pair(
    r_angstrom: float,
    gamma_a: float,
    gamma_b: float,
    unit_freq_hz: float = 1e9,
) -> float:
    """Compute the dipolar coupling prefactor mu_0 * gamma_a * gamma_b * hbar / (4pi r^3).

    Parameters
    ----------
    r_angstrom : float
        Distance in Angstrom.
    gamma_a, gamma_b : float
        Gyromagnetic ratios in rad/s/T.
    unit_freq_hz : float
        Frequency unit for the output (default 1e9 for GHz).

    Returns
    -------
    float
        Coupling prefactor in the requested frequency unit.
    """
    r_m = r_angstrom * ANGSTROM_TO_METER
    prefactor_si = MU_0 * gamma_a * gamma_b * HBAR_SI / (4.0 * np.pi * r_m**3)
    return prefactor_si / (2.0 * np.pi * unit_freq_hz)


def dipolar_prefactor(r_angstrom: float, unit_freq_hz: float = 1e9) -> float:
    """Electron-nuclear dipolar coupling prefactor used in the central-spin model."""
    return dipolar_prefactor_pair(r_angstrom, GAMMA_E, GAMMA_13C, unit_freq_hz=unit_freq_hz)


def dipolar_prefactor_nuclear_nuclear(r_angstrom: float, unit_freq_hz: float = 1e9) -> float:
    """13C-13C dipolar prefactor in the requested frequency unit."""
    return dipolar_prefactor_pair(r_angstrom, GAMMA_13C, GAMMA_13C, unit_freq_hz=unit_freq_hz)


def sim_time_to_microseconds(t_sim: float, freq_unit_hz: float = 1e5) -> float:
    """Convert simulation time units to microseconds.

    With the default freq_unit_hz=1e5, one simulation time unit
    corresponds to 1/1e5 s = 10 µs.
    """
    return t_sim / freq_unit_hz * 1e6


def coupling_khz(r_angstrom: float) -> float:
    """Electron-nuclear dipolar coupling in kHz for a given distance in Angstrom."""
    return dipolar_prefactor(r_angstrom, unit_freq_hz=1e3)
