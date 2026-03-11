from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .operators import pauli_x, pauli_y, pauli_z, spin_matrices

PRODUCT_ORDER_PSI_CHI = "psi-chi"
PRODUCT_ORDER_CHI_PSI = "chi-psi"


def matlab_step_count(dt: float, t_max: float) -> int:
    return int(round(t_max / dt)) + 1


def reference_step_count(dt: float, t_max: float) -> int:
    return int(round(t_max / dt))


def kron_state(psi: np.ndarray, chi: np.ndarray, order: str = PRODUCT_ORDER_PSI_CHI) -> np.ndarray:
    if order == PRODUCT_ORDER_PSI_CHI:
        return np.kron(psi, chi)
    if order == PRODUCT_ORDER_CHI_PSI:
        return np.kron(chi, psi)
    raise ValueError(f"Unsupported product order: {order}")


def embed_system_op(op: np.ndarray, env_dim: int, order: str) -> np.ndarray:
    eye_env = np.eye(env_dim, dtype=np.complex128)
    if order == PRODUCT_ORDER_PSI_CHI:
        return np.kron(op, eye_env)
    if order == PRODUCT_ORDER_CHI_PSI:
        return np.kron(eye_env, op)
    raise ValueError(f"Unsupported product order: {order}")


def embed_environment_op(op: np.ndarray, sys_dim: int, order: str) -> np.ndarray:
    eye_sys = np.eye(sys_dim, dtype=np.complex128)
    if order == PRODUCT_ORDER_PSI_CHI:
        return np.kron(eye_sys, op)
    if order == PRODUCT_ORDER_CHI_PSI:
        return np.kron(op, eye_sys)
    raise ValueError(f"Unsupported product order: {order}")


def interaction_operator(a: np.ndarray, b: np.ndarray, order: str) -> np.ndarray:
    if order == PRODUCT_ORDER_PSI_CHI:
        return np.kron(a, b)
    if order == PRODUCT_ORDER_CHI_PSI:
        return np.kron(b, a)
    raise ValueError(f"Unsupported product order: {order}")


@dataclass(frozen=True)
class LocalModel:
    h1: np.ndarray
    h2: np.ndarray
    a: np.ndarray
    b: np.ndarray
    hbar: float = 1.0
    interaction_scale: float = 1.0

    @property
    def system_dim(self) -> int:
        return self.h1.shape[0]

    @property
    def environment_dim(self) -> int:
        return self.h2.shape[0]

    def full_hamiltonian(self, order: str) -> np.ndarray:
        h_sys = embed_system_op(self.h1, self.environment_dim, order)
        h_env = embed_environment_op(self.h2, self.system_dim, order)
        h_int = -self.interaction_scale * interaction_operator(self.a, self.b, order)
        return h_sys + h_env + h_int


@dataclass(frozen=True)
class NVModel:
    isotope: int
    hamiltonian: np.ndarray
    initial_psi: np.ndarray
    initial_chi: np.ndarray
    hbar: float = 1.0
    dt: float = 1e-2
    t_max: float = 5.0


def build_two_spin_model(hbar: float = 1.0) -> LocalModel:
    sigma_x = pauli_x()
    sigma_z = pauli_z()
    h1 = hbar / 2 * sigma_z
    h2 = hbar / 2 * sigma_z
    return LocalModel(h1=h1, h2=h2, a=sigma_x, b=sigma_x, hbar=hbar, interaction_scale=hbar)


def build_higher_spin_model(s: float, hbar: float = 1.0) -> LocalModel:
    sx, _, sz = spin_matrices(s, hbar=hbar)
    m = s
    a = sx / m
    b = sx / m
    h1 = hbar / 2 * sz
    h2 = hbar / 2 * sz
    return LocalModel(h1=h1, h2=h2, a=a, b=b, hbar=hbar, interaction_scale=hbar)


def build_nv_model(isotope: int, hbar: float = 1.0, dt: float = 1e-2, t_max: float = 5.0) -> NVModel:
    if isotope == 15:
        nuclear_spin = 0.5
        a_perpendicular = 3.65
        a_parallel = 3.03
    elif isotope == 14:
        nuclear_spin = 1.0
        a_perpendicular = -2.7
        a_parallel = -2.14
    else:
        raise ValueError("The archived MATLAB script supports only 14N and 15N.")

    electronic_spin = 1.0
    d_s = int(round(2 * electronic_spin + 1))
    d_i = int(round(2 * nuclear_spin + 1))

    sx_e, sy_e, sz_e = spin_matrices(electronic_spin, hbar=hbar)
    ix_n, iy_n, iz_n = spin_matrices(nuclear_spin, hbar=hbar)

    s_x = np.kron(sx_e, np.eye(d_i, dtype=np.complex128))
    s_y = np.kron(sy_e, np.eye(d_i, dtype=np.complex128))
    s_z = np.kron(sz_e, np.eye(d_i, dtype=np.complex128))

    i_x = np.kron(np.eye(d_s, dtype=np.complex128), ix_n)
    i_y = np.kron(np.eye(d_s, dtype=np.complex128), iy_n)
    i_z = np.kron(np.eye(d_s, dtype=np.complex128), iz_n)

    d_ges = 2.88
    p_ges = -5.04 if nuclear_spin == 1.0 else 0.0

    hamiltonian = (
        d_ges * (s_z @ s_z - electronic_spin * (electronic_spin + 1) / 3 * np.eye(s_z.shape[0], dtype=np.complex128))
        + a_parallel * (s_z @ i_z)
        + a_perpendicular * (s_x @ i_x + s_y @ i_y)
        + p_ges * (i_z @ i_z - nuclear_spin * (nuclear_spin - 3) / 3 * np.eye(i_z.shape[0], dtype=np.complex128))
    )

    psi = np.zeros(d_s, dtype=np.complex128)
    chi = np.zeros(d_i, dtype=np.complex128)
    psi[0] = 1.0
    chi[-1] = 1.0

    return NVModel(
        isotope=isotope,
        hamiltonian=hamiltonian,
        initial_psi=psi,
        initial_chi=chi,
        hbar=hbar,
        dt=dt,
        t_max=t_max,
    )
