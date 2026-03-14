from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .operators import kron_state, pauli_x, pauli_z, spin_matrices


@dataclass(frozen=True)
class ProductStateBenchmark:
    psi0: np.ndarray
    chi0: np.ndarray
    h1: np.ndarray
    h2: np.ndarray
    a: np.ndarray
    b: np.ndarray
    hbar: float = 1.0
    dt: float = 1e-2
    t_max: float = 1.0

    @property
    def n_steps(self) -> int:
        return int(round(self.t_max / self.dt))

    @property
    def phi0(self) -> np.ndarray:
        return kron_state(self.psi0, self.chi0)

    @property
    def interaction_hamiltonian(self) -> np.ndarray:
        return -self.hbar * np.kron(self.a, self.b)

    @property
    def full_hamiltonian(self) -> np.ndarray:
        h_sys = np.kron(self.h1, np.eye(self.h2.shape[0], dtype=np.complex128))
        h_env = np.kron(np.eye(self.h1.shape[0], dtype=np.complex128), self.h2)
        return h_sys + h_env + self.interaction_hamiltonian


class TwoSpinBenchmark(ProductStateBenchmark):
    pass


class HigherSpinBenchmark(ProductStateBenchmark):
    spin: float


def _normalized(entries: list[complex]) -> np.ndarray:
    vector = np.array(entries, dtype=np.complex128)
    return vector / np.linalg.norm(vector)


def build_default_two_spin_benchmark(*, dt: float = 1e-2, t_max: float = 1.0, hbar: float = 1.0) -> TwoSpinBenchmark:
    sigma_x = pauli_x()
    sigma_z = pauli_z()
    psi0 = _normalized([1.0, 1.0j])
    chi0 = _normalized([1.0j, 1.0])
    h1 = hbar / 2.0 * sigma_z
    h2 = hbar / 2.0 * sigma_z
    return TwoSpinBenchmark(
        psi0=psi0,
        chi0=chi0,
        h1=h1,
        h2=h2,
        a=sigma_x,
        b=sigma_x,
        hbar=hbar,
        dt=dt,
        t_max=t_max,
    )


def build_default_higher_spin_benchmark(
    *,
    spin: float = 2.5,
    dt: float = 1e-2,
    t_max: float = 1.0,
    hbar: float = 1.0,
) -> ProductStateBenchmark:
    sx, _sy, sz = spin_matrices(spin, hbar=hbar)
    dim = sx.shape[0]
    psi0 = np.zeros(dim, dtype=np.complex128)
    chi0 = np.zeros(dim, dtype=np.complex128)
    psi0[0] = 1.0
    chi0[-1] = 1.0
    interaction_scale = spin
    a = sx / interaction_scale
    b = sx / interaction_scale
    h1 = hbar / 2.0 * sz
    h2 = hbar / 2.0 * sz
    return ProductStateBenchmark(
        psi0=psi0,
        chi0=chi0,
        h1=h1,
        h2=h2,
        a=a,
        b=b,
        hbar=hbar,
        dt=dt,
        t_max=t_max,
    )
