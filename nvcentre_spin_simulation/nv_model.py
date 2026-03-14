"""NV-centre + nitrogen Hamiltonian model and exact propagation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .operators import spin_matrices


@dataclass(frozen=True)
class NVNitrogenModel:
    isotope: int
    hamiltonian: np.ndarray
    psi0: np.ndarray
    chi0: np.ndarray
    hbar: float
    dt: float
    t_max: float
    sx_e: np.ndarray
    sy_e: np.ndarray
    sz_e: np.ndarray

    @property
    def n_steps(self) -> int:
        return int(round(self.t_max / self.dt))


def build_nv_nitrogen_model(
    isotope: int,
    *,
    B_z: float = 0.0,
    hbar: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
) -> NVNitrogenModel:
    """Build the NV-centre + nitrogen Hamiltonian for 14N or 15N.

    Parameters follow the verification/models.py reference with an optional
    external magnetic field term gamma_e * B_z * S_z.
    """
    if isotope == 15:
        nuclear_spin = 0.5
        a_perpendicular = 3.65
        a_parallel = 3.03
    elif isotope == 14:
        nuclear_spin = 1.0
        a_perpendicular = -2.7
        a_parallel = -2.14
    else:
        raise ValueError("Only 14N and 15N isotopes are supported.")

    electronic_spin = 1.0
    d_s = int(round(2 * electronic_spin + 1))
    d_i = int(round(2 * nuclear_spin + 1))

    sx_e, sy_e, sz_e = spin_matrices(electronic_spin, hbar=hbar)
    ix_n, iy_n, iz_n = spin_matrices(nuclear_spin, hbar=hbar)

    eye_i = np.eye(d_i, dtype=np.complex128)
    eye_s = np.eye(d_s, dtype=np.complex128)

    s_x = np.kron(sx_e, eye_i)
    s_y = np.kron(sy_e, eye_i)
    s_z = np.kron(sz_e, eye_i)

    i_x = np.kron(eye_s, ix_n)
    i_y = np.kron(eye_s, iy_n)
    i_z = np.kron(eye_s, iz_n)

    d_ges = 2.88
    p_ges = -5.04 if nuclear_spin == 1.0 else 0.0

    dim = d_s * d_i
    eye_full = np.eye(dim, dtype=np.complex128)

    hamiltonian = (
        d_ges * (s_z @ s_z - electronic_spin * (electronic_spin + 1) / 3.0 * eye_full)
        + a_parallel * (s_z @ i_z)
        + a_perpendicular * (s_x @ i_x + s_y @ i_y)
        + p_ges * (i_z @ i_z - nuclear_spin * (nuclear_spin - 3) / 3.0 * eye_full)
    )

    if B_z != 0.0:
        from .constants import GAMMA_E
        hamiltonian = hamiltonian + GAMMA_E * B_z * s_z

    psi0 = np.zeros(d_s, dtype=np.complex128)
    chi0 = np.zeros(d_i, dtype=np.complex128)
    psi0[0] = 1.0
    chi0[-1] = 1.0

    return NVNitrogenModel(
        isotope=isotope,
        hamiltonian=hamiltonian,
        psi0=psi0,
        chi0=chi0,
        hbar=hbar,
        dt=dt,
        t_max=t_max,
        sx_e=sx_e,
        sy_e=sy_e,
        sz_e=sz_e,
    )


def propagate_nv_exact(model: NVNitrogenModel) -> np.ndarray:
    """Exact unitary propagation of the full NV + nitrogen system."""
    phi0 = np.kron(model.psi0, model.chi0)
    unitary = expm(-1.0j / model.hbar * model.hamiltonian * model.dt)
    phi = phi0.copy()
    for _ in range(model.n_steps):
        phi = unitary @ phi
    return phi
