"""Exact small-bath propagation for interacting NV + 13C bath models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .bath_observables import coherence_amplitude_from_density_element
from .interacting_bath_model import InteractingBathModel


@dataclass(frozen=True)
class ExactInteractingEvolutionResult:
    times: np.ndarray
    mean_sx: np.ndarray
    mean_sy: np.ndarray
    mean_sz: np.ndarray
    rho_0m1: np.ndarray
    coherence_0m1: np.ndarray
    final_state_norm: float
    final_state: np.ndarray


def _kron_all(operators: list[np.ndarray]) -> np.ndarray:
    result = operators[0]
    for operator in operators[1:]:
        result = np.kron(result, operator)
    return result


def build_full_interacting_hamiltonian(model: InteractingBathModel) -> np.ndarray:
    """Build the exact full Hamiltonian in system-first tensor ordering."""
    base = model.base_model
    identity_system = np.eye(base.h_nv.shape[0], dtype=np.complex128)
    identity_bath = np.eye(2, dtype=np.complex128)
    bath_dim = 2 ** base.n_bath
    h_full = np.kron(base.h_nv, np.eye(bath_dim, dtype=np.complex128))

    for spin_index in range(base.n_bath):
        operators = [identity_system]
        for other_index in range(base.n_bath):
            operators.append(base.h_bath[other_index] if other_index == spin_index else identity_bath)
        h_full = h_full + _kron_all(operators)

    coupling_scale = getattr(model, 'nv_bath_coupling_scale', 1.0)
    for spin_index in range(base.n_bath):
        for axis in range(3):
            operators = [base.system_ops[axis]]
            for other_index in range(base.n_bath):
                operators.append(base.bath_ops[other_index][axis] if other_index == spin_index else identity_bath)
            h_full = h_full + coupling_scale * _kron_all(operators)

    ix = 0.5 * base.hbar * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    iy = 0.5 * base.hbar * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    iz = 0.5 * base.hbar * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    single_spin_ops = (ix, iy, iz)

    use_secular = getattr(model, 'secular_approximation', True)

    for left in range(base.n_bath):
        for right in range(left + 1, base.n_bath):
            coupling = model.bath_pair_couplings[left, right]
            if abs(coupling) < 1e-30 and use_secular:
                continue
            # Build all 9 spin operator pair products for this pair
            pair_ops = {}
            for a_idx, a_op in enumerate(single_spin_ops):
                for b_idx, b_op in enumerate(single_spin_ops):
                    factors = [identity_system]
                    for spin_index in range(base.n_bath):
                        if spin_index == left:
                            factors.append(a_op)
                        elif spin_index == right:
                            factors.append(b_op)
                        else:
                            factors.append(identity_bath)
                    pair_ops[(a_idx, b_idx)] = _kron_all(factors)

            if use_secular:
                # Secular: d * (Iz*Iz - 0.5*(Ix*Ix + Iy*Iy))
                h_full = h_full + coupling * pair_ops[(2, 2)]
                h_full = h_full - 0.5 * coupling * (pair_ops[(0, 0)] + pair_ops[(1, 1)])
            else:
                # Full dipolar: sum_{a,b} strength * T_{a,b} * I_a * I_b
                full_strengths = getattr(model, 'full_dipolar_strengths', None)
                full_dir_tensors = getattr(model, 'full_dipolar_dir_tensors', None)
                if full_strengths is not None and full_dir_tensors is not None:
                    strength = full_strengths[left, right]
                    if abs(strength) < 1e-30:
                        continue
                    for a_idx in range(3):
                        for b_idx in range(3):
                            coeff = strength * full_dir_tensors[left, right, a_idx, b_idx]
                            if abs(coeff) > 1e-30:
                                h_full = h_full + coeff * pair_ops[(a_idx, b_idx)]
                else:
                    # Fallback to secular if full dipolar data not available
                    h_full = h_full + coupling * pair_ops[(2, 2)]
                    h_full = h_full - 0.5 * coupling * (pair_ops[(0, 0)] + pair_ops[(1, 1)])

    return h_full


def build_full_interacting_initial_state(model: InteractingBathModel) -> np.ndarray:
    state = model.base_model.psi0.copy()
    for chi in model.base_model.chi0_list:
        state = np.kron(state, chi)
    return state


def reduced_system_density(phi: np.ndarray, n_bath: int) -> np.ndarray:
    bath_dim = 2 ** n_bath
    reshaped = phi.reshape(3, bath_dim)
    return reshaped @ reshaped.conj().T


def exact_system_observables(phi: np.ndarray, model: InteractingBathModel) -> tuple[float, float, float, complex]:
    rho_s = reduced_system_density(phi, model.n_bath)
    mean_sx = float(np.real(np.trace(rho_s @ model.system_ops[0])))
    mean_sy = float(np.real(np.trace(rho_s @ model.system_ops[1])))
    mean_sz = float(np.real(np.trace(rho_s @ model.system_ops[2])))
    rho_0m1 = complex(rho_s[1, 2])
    return mean_sx, mean_sy, mean_sz, rho_0m1


def _full_system_pulse(model: InteractingBathModel) -> np.ndarray:
    bath_dim = 2 ** model.n_bath
    return np.kron(model.pulse_sequence.system_pulse, np.eye(bath_dim, dtype=np.complex128))


def propagate_exact_interacting_observables(
    model: InteractingBathModel,
    *,
    max_n_bath: int = 6,
    max_cpmg_n_bath: int = 4,
    initial_state: np.ndarray | None = None,
) -> ExactInteractingEvolutionResult:
    """Exact propagation with pulse control for small interacting baths."""
    if model.n_bath > max_n_bath:
        raise ValueError(f"Exact interacting propagation is limited to n_bath <= {max_n_bath}.")
    if model.sequence_name.startswith("cpmg-") and model.n_bath > max_cpmg_n_bath:
        raise ValueError(
            f"Exact CPMG propagation is limited to n_bath <= {max_cpmg_n_bath} for the current validation path."
        )

    h_full = build_full_interacting_hamiltonian(model)
    u_free = expm(-1.0j / model.hbar * h_full * model.dt)
    pulse = _full_system_pulse(model)
    pulse_steps = set(model.pulse_sequence.pulse_steps)
    phi = build_full_interacting_initial_state(model) if initial_state is None else initial_state.astype(np.complex128, copy=True)

    n_steps = model.n_steps
    times = np.linspace(0.0, model.t_max, n_steps + 1)
    mean_sx = np.zeros(n_steps + 1)
    mean_sy = np.zeros(n_steps + 1)
    mean_sz = np.zeros(n_steps + 1)
    rho_0m1 = np.zeros(n_steps + 1, dtype=np.complex128)

    mean_sx[0], mean_sy[0], mean_sz[0], rho_0m1[0] = exact_system_observables(phi, model)
    for step in range(n_steps):
        phi = u_free @ phi
        if (step + 1) in pulse_steps:
            phi = pulse @ phi
        mean_sx[step + 1], mean_sy[step + 1], mean_sz[step + 1], rho_0m1[step + 1] = exact_system_observables(phi, model)

    return ExactInteractingEvolutionResult(
        times=times,
        mean_sx=mean_sx,
        mean_sy=mean_sy,
        mean_sz=mean_sz,
        rho_0m1=rho_0m1,
        coherence_0m1=np.asarray(coherence_amplitude_from_density_element(rho_0m1), dtype=float),
        final_state_norm=float(np.linalg.norm(phi)),
        final_state=phi.copy(),
    )
