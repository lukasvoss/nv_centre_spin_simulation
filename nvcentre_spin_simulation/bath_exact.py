"""Exact small-bath propagation for the NV + 13C model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .bath_observables import coherence_amplitude_from_density_element
from .nv_bath_model import NVBathModel


@dataclass(frozen=True)
class ExactBathEvolutionResult:
    times: np.ndarray
    mean_sx: np.ndarray
    mean_sy: np.ndarray
    mean_sz: np.ndarray
    rho_0m1: np.ndarray
    coherence_0m1: np.ndarray
    final_state_norm: float


def _kron_all(operators: list[np.ndarray]) -> np.ndarray:
    result = operators[0]
    for operator in operators[1:]:
        result = np.kron(result, operator)
    return result


def build_full_bath_hamiltonian(model: NVBathModel) -> np.ndarray:
    """Build the exact full Hamiltonian in system-first tensor ordering."""
    bath_dim = 2 ** model.n_bath
    identity_system = np.eye(model.h_nv.shape[0], dtype=np.complex128)
    identity_bath = np.eye(2, dtype=np.complex128)

    h_full = np.kron(model.h_nv, np.eye(bath_dim, dtype=np.complex128))

    for alpha in range(model.n_bath):
        operators = [identity_system]
        for beta in range(model.n_bath):
            operators.append(model.h_bath[beta] if beta == alpha else identity_bath)
        h_full = h_full + _kron_all(operators)

    for alpha in range(model.n_bath):
        for j in range(3):
            operators = [model.system_ops[j]]
            for beta in range(model.n_bath):
                operators.append(model.bath_ops[beta][j] if beta == alpha else identity_bath)
            h_full = h_full + _kron_all(operators)

    return h_full


def build_full_bath_initial_state(model: NVBathModel) -> np.ndarray:
    """Build the full product initial state in system-first tensor ordering."""
    state = model.psi0
    for chi in model.chi0_list:
        state = np.kron(state, chi)
    return state


def reduced_system_density(phi: np.ndarray, n_bath: int) -> np.ndarray:
    """Partial trace over bath degrees of freedom for a pure state."""
    bath_dim = 2 ** n_bath
    reshaped = phi.reshape(3, bath_dim)
    return reshaped @ reshaped.conj().T


def exact_system_observables(phi: np.ndarray, model: NVBathModel) -> tuple[float, float, float, complex]:
    """System observables extracted from the reduced density matrix."""
    rho_s = reduced_system_density(phi, model.n_bath)
    mean_sx = float(np.real(np.trace(rho_s @ model.system_ops[0])))
    mean_sy = float(np.real(np.trace(rho_s @ model.system_ops[1])))
    mean_sz = float(np.real(np.trace(rho_s @ model.system_ops[2])))
    rho_0m1 = complex(rho_s[1, 2])
    return mean_sx, mean_sy, mean_sz, rho_0m1


def propagate_exact_bath_observables(
    model: NVBathModel,
    *,
    max_n_bath: int = 2,
) -> ExactBathEvolutionResult:
    """Exact propagation for small baths, intended for N <= 2 validation."""
    if model.n_bath > max_n_bath:
        raise ValueError(
            f"Exact bath propagation is limited to n_bath <= {max_n_bath} for this validation path."
        )

    h_full = build_full_bath_hamiltonian(model)
    u_exact = expm(-1.0j / model.hbar * h_full * model.dt)
    phi = build_full_bath_initial_state(model)

    n_steps = model.n_steps
    times = np.linspace(0.0, model.t_max, n_steps + 1)
    mean_sx = np.zeros(n_steps + 1)
    mean_sy = np.zeros(n_steps + 1)
    mean_sz = np.zeros(n_steps + 1)
    rho_0m1 = np.zeros(n_steps + 1, dtype=np.complex128)

    mean_sx[0], mean_sy[0], mean_sz[0], rho_0m1[0] = exact_system_observables(phi, model)
    for step in range(n_steps):
        phi = u_exact @ phi
        mean_sx[step + 1], mean_sy[step + 1], mean_sz[step + 1], rho_0m1[step + 1] = exact_system_observables(phi, model)

    return ExactBathEvolutionResult(
        times=times,
        mean_sx=mean_sx,
        mean_sy=mean_sy,
        mean_sz=mean_sz,
        rho_0m1=rho_0m1,
        coherence_0m1=np.asarray(coherence_amplitude_from_density_element(rho_0m1), dtype=float),
        final_state_norm=float(np.linalg.norm(phi)),
    )
