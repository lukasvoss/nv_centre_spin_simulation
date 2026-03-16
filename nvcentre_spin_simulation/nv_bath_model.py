"""NV-centre + 13C nuclear spin bath model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .bath_geometry import BathConfiguration, build_bath_configuration
from .constants import D_ZFS_GHZ, GAMMA_13C
from .operators import pauli_x, pauli_y, pauli_z, spin_matrices


@dataclass(frozen=True)
class NVBathModel:
    # NV electronic spin (S=1)
    h_nv: np.ndarray                    # 3x3 free Hamiltonian
    system_ops: List[np.ndarray]        # [S_x, S_y, S_z] each 3x3
    psi0: np.ndarray                    # (3,) initial state

    # N bath spins (each I=1/2)
    n_bath: int
    h_bath: List[np.ndarray]            # N x 2x2 free Hamiltonians
    bath_ops: List[List[np.ndarray]]    # [alpha][j] -> 2x2 operator B_{j,alpha}
    chi0_list: List[np.ndarray]         # N x (2,) initial states

    # Metadata
    bath_config: BathConfiguration
    hbar: float
    dt: float
    t_max: float
    nv_state_label: str

    @property
    def n_steps(self) -> int:
        return int(round(self.t_max / self.dt))


def build_nv_initial_state(label: str = "ms0") -> np.ndarray:
    """Build a normalized NV electronic spin state in the {|+1>, |0>, |-1>} basis."""
    states = {
        "ms+1": np.array([1.0, 0.0, 0.0], dtype=np.complex128),
        "ms0": np.array([0.0, 1.0, 0.0], dtype=np.complex128),
        "ms-1": np.array([0.0, 0.0, 1.0], dtype=np.complex128),
        # Ramsey preparation in the {|0>, |-1>} qubit subspace.
        "ramsey-0-1": np.array([0.0, 1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0),
        # Alternative Ramsey preparation in the {|+1>, |0>} subspace.
        "ramsey+1-0": np.array([1.0, 1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0),
    }
    try:
        return states[label].copy()
    except KeyError as exc:
        valid = ", ".join(sorted(states))
        raise ValueError(f"Unsupported NV initial state {label!r}. Valid options: {valid}") from exc


def build_nv_bath_model(
    n_bath: int,
    r_min: float,
    r_max: float,
    *,
    B_z: float = 0.0,
    seed: int = 42,
    hbar: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 1.0,
    freq_unit_hz: float = 1e9,
    nv_state: str = "ms0",
    bath_config: BathConfiguration | None = None,
) -> NVBathModel:
    """Build the NV + 13C bath model.

    Parameters
    ----------
    n_bath : int
        Number of bath spins.
    r_min, r_max : float
        Inner and outer radii of the bath shell in Angstrom.
    B_z : float
        External magnetic field along z in Tesla.
    seed : int
        RNG seed for bath geometry.
    hbar : float
        Reduced Planck constant (default 1 for natural units).
    dt : float
        Time step.
    t_max : float
        Total simulation time.
    freq_unit_hz : float
        Frequency unit for coupling tensors (default 1e9 for GHz).
    """
    if bath_config is None:
        rng = np.random.default_rng(seed)
        bath_config = build_bath_configuration(n_bath, r_min, r_max, rng, freq_unit_hz=freq_unit_hz)

    # NV electronic spin operators (S=1)
    sx_e, sy_e, sz_e = spin_matrices(1.0, hbar=hbar)
    system_ops = [sx_e, sy_e, sz_e]

    # NV free Hamiltonian: D * S_z^2 (+ gamma_e * B_z * S_z)
    h_nv = D_ZFS_GHZ * sz_e @ sz_e
    if B_z != 0.0:
        from .constants import GAMMA_E
        gamma_e_ghz = GAMMA_E / (2.0 * np.pi * freq_unit_hz)
        h_nv = h_nv + gamma_e_ghz * B_z * sz_e

    # Bath spin operators (I=1/2) - use Pauli matrices scaled by hbar/2
    ix = hbar / 2.0 * pauli_x()
    iy = hbar / 2.0 * pauli_y()
    iz = hbar / 2.0 * pauli_z()
    nuclear_ops = [ix, iy, iz]  # indexed as [k] for k in {x,y,z} = {0,1,2}

    # Bath free Hamiltonians and coupling operators
    h_bath = []
    bath_ops = []  # bath_ops[alpha][j] = B_{j,alpha} = sum_k T^alpha_{jk} * I_k
    chi0_list = []

    # Nuclear Zeeman in the same frequency units
    gamma_n_freq = GAMMA_13C / (2.0 * np.pi * freq_unit_hz)

    for alpha in range(n_bath):
        # Free Hamiltonian: -gamma_n * B_z * I_z
        h_alpha = -gamma_n_freq * B_z * iz
        h_bath.append(h_alpha)

        # Coupling operators: B_{j,alpha} = sum_k T^alpha_{jk} * I_k
        T = bath_config.coupling_tensors[alpha]
        ops_alpha = []
        for j in range(3):  # j = x, y, z
            B_j_alpha = sum(T[j, k] * nuclear_ops[k] for k in range(3))
            ops_alpha.append(B_j_alpha)
        bath_ops.append(ops_alpha)

        # Initial state: spin up |↑⟩
        chi0 = np.array([1.0, 0.0], dtype=np.complex128)
        chi0_list.append(chi0)

    psi0 = build_nv_initial_state(nv_state)

    return NVBathModel(
        h_nv=h_nv,
        system_ops=system_ops,
        psi0=psi0,
        n_bath=n_bath,
        h_bath=h_bath,
        bath_ops=bath_ops,
        chi0_list=chi0_list,
        bath_config=bath_config,
        hbar=hbar,
        dt=dt,
        t_max=t_max,
        nv_state_label=nv_state,
    )
