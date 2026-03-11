from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .models import kron_state
from .scenarios import ResolvedScenario


@dataclass(frozen=True)
class TrajectoryResult:
    psi: np.ndarray
    chi: np.ndarray
    phi: np.ndarray
    psi_norm: float
    chi_norm: float
    phi_norm: float


def _unitary(local_h: np.ndarray, dt: float, hbar: float) -> np.ndarray:
    return expm(-1.0j / hbar * local_h * dt)


def propagate_exact_state(
    phi: np.ndarray,
    hamiltonian: np.ndarray,
    *,
    dt: float,
    n_steps: int,
    hbar: float,
) -> np.ndarray:
    unitary = expm(-1.0j / hbar * hamiltonian * dt)
    propagated = phi.copy()
    for _ in range(n_steps):
        propagated = unitary @ propagated
    return propagated


def exact_result(scenario: ResolvedScenario) -> TrajectoryResult:
    phi0 = kron_state(scenario.initial_psi, scenario.initial_chi, order=scenario.product_order)
    hamiltonian = scenario.model.full_hamiltonian(scenario.product_order)
    phi = propagate_exact_state(
        phi0,
        hamiltonian,
        dt=scenario.dt,
        n_steps=scenario.n_steps,
        hbar=scenario.model.hbar,
    )
    return TrajectoryResult(
        psi=scenario.initial_psi.copy(),
        chi=scenario.initial_chi.copy(),
        phi=phi,
        psi_norm=float(np.linalg.norm(scenario.initial_psi)),
        chi_norm=float(np.linalg.norm(scenario.initial_chi)),
        phi_norm=float(np.linalg.norm(phi)),
    )


def run_normal_jump_trajectory(scenario: ResolvedScenario, rng: np.random.Generator) -> TrajectoryResult:
    psi = scenario.initial_psi.copy()
    chi = scenario.initial_chi.copy()
    u1 = _unitary(scenario.model.h1, scenario.dt, scenario.model.hbar)
    u2 = _unitary(scenario.model.h2, scenario.dt, scenario.model.hbar)

    for _ in range(scenario.n_steps):
        a_psi = scenario.model.a @ psi
        b_chi = scenario.model.b @ chi
        gamma = (np.linalg.norm(a_psi) * np.linalg.norm(b_chi)) / (np.linalg.norm(psi) * np.linalg.norm(chi))
        probability = gamma * scenario.dt

        if rng.random() < probability:
            psi = np.sqrt(1.0j) * (np.linalg.norm(psi) / np.linalg.norm(a_psi)) * a_psi
            chi = np.sqrt(1.0j) * (np.linalg.norm(chi) / np.linalg.norm(b_chi)) * b_chi
        else:
            psi = u1 @ psi + 0.5 * gamma * psi * scenario.dt
            chi = u2 @ chi + 0.5 * gamma * chi * scenario.dt

    phi = kron_state(psi, chi, order=scenario.product_order)
    return TrajectoryResult(
        psi=psi,
        chi=chi,
        phi=phi,
        psi_norm=float(np.linalg.norm(psi)),
        chi_norm=float(np.linalg.norm(chi)),
        phi_norm=float(np.linalg.norm(phi)),
    )


def run_mean_field_jump_trajectory(scenario: ResolvedScenario, rng: np.random.Generator) -> TrajectoryResult:
    psi = scenario.initial_psi.copy()
    chi = scenario.initial_chi.copy()
    u1 = _unitary(scenario.model.h1, scenario.dt, scenario.model.hbar)
    u2 = _unitary(scenario.model.h2, scenario.dt, scenario.model.hbar)
    identity_a = np.eye(scenario.model.a.shape[0], dtype=np.complex128)
    identity_b = np.eye(scenario.model.b.shape[0], dtype=np.complex128)

    for _ in range(scenario.n_steps):
        mean_a = (psi.conj().T @ scenario.model.a @ psi) / (psi.conj().T @ psi)
        mean_b = (chi.conj().T @ scenario.model.b @ chi) / (chi.conj().T @ chi)
        delta_a = scenario.model.a - mean_a * identity_a
        delta_b = scenario.model.b - mean_b * identity_b

        delta_a_psi = delta_a @ psi
        delta_b_chi = delta_b @ chi
        gamma = (np.linalg.norm(delta_a_psi) * np.linalg.norm(delta_b_chi)) / (np.linalg.norm(psi) * np.linalg.norm(chi))
        probability = gamma * scenario.dt

        if rng.random() < probability:
            psi = np.sqrt(1.0j) * (np.linalg.norm(psi) / np.linalg.norm(delta_a_psi)) * delta_a_psi
            chi = np.sqrt(1.0j) * (np.linalg.norm(chi) / np.linalg.norm(delta_b_chi)) * delta_b_chi
        else:
            psi = u1 @ psi + (1.0j * mean_b) * (scenario.model.a @ psi) * scenario.dt + 0.5 * gamma * psi * scenario.dt
            chi = u2 @ chi + (1.0j * mean_a) * (scenario.model.b @ chi) * scenario.dt + 0.5 * gamma * chi * scenario.dt

    phi = kron_state(psi, chi, order=scenario.product_order)
    return TrajectoryResult(
        psi=psi,
        chi=chi,
        phi=phi,
        psi_norm=float(np.linalg.norm(psi)),
        chi_norm=float(np.linalg.norm(chi)),
        phi_norm=float(np.linalg.norm(phi)),
    )


def run_trajectory(scenario: ResolvedScenario, rng: np.random.Generator | None = None) -> TrajectoryResult:
    if scenario.algorithm == "exact_unitary":
        return exact_result(scenario)
    if rng is None:
        raise ValueError("A random generator is required for stochastic trajectories.")
    if scenario.algorithm == "normal_jump":
        return run_normal_jump_trajectory(scenario, rng)
    if scenario.algorithm == "mean_field_jump":
        return run_mean_field_jump_trajectory(scenario, rng)
    raise ValueError(f"Unsupported algorithm: {scenario.algorithm}")


def _stack_product_states(psi: np.ndarray, chi: np.ndarray, order: str) -> np.ndarray:
    if order == "psi-chi":
        tensor = np.einsum("in,jn->ijn", psi, chi)
    elif order == "chi-psi":
        tensor = np.einsum("in,jn->ijn", chi, psi)
    else:
        raise ValueError(f"Unsupported product order: {order}")
    return tensor.reshape(tensor.shape[0] * tensor.shape[1], tensor.shape[2])


def run_stochastic_batch(scenario: ResolvedScenario, *, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if scenario.algorithm not in {"normal_jump", "mean_field_jump"}:
        raise ValueError("Batch execution is implemented only for stochastic scenarios.")

    psi = np.repeat(scenario.initial_psi[:, np.newaxis], n_samples, axis=1)
    chi = np.repeat(scenario.initial_chi[:, np.newaxis], n_samples, axis=1)

    u1 = _unitary(scenario.model.h1, scenario.dt, scenario.model.hbar)
    u2 = _unitary(scenario.model.h2, scenario.dt, scenario.model.hbar)

    for _ in range(scenario.n_steps):
        a_psi = scenario.model.a @ psi
        b_chi = scenario.model.b @ chi
        psi_norm = np.linalg.norm(psi, axis=0)
        chi_norm = np.linalg.norm(chi, axis=0)

        if scenario.algorithm == "normal_jump":
            jump_vec_psi = a_psi
            jump_vec_chi = b_chi
            jump_norm_psi = np.linalg.norm(a_psi, axis=0)
            jump_norm_chi = np.linalg.norm(b_chi, axis=0)
            gamma = (jump_norm_psi * jump_norm_chi) / (psi_norm * chi_norm)
            no_jump_psi = u1 @ psi + psi * (0.5 * gamma * scenario.dt)[np.newaxis, :]
            no_jump_chi = u2 @ chi + chi * (0.5 * gamma * scenario.dt)[np.newaxis, :]
        else:
            psi_norm_sq = np.sum(np.abs(psi) ** 2, axis=0)
            chi_norm_sq = np.sum(np.abs(chi) ** 2, axis=0)
            mean_a = np.sum(np.conj(psi) * a_psi, axis=0) / psi_norm_sq
            mean_b = np.sum(np.conj(chi) * b_chi, axis=0) / chi_norm_sq
            jump_vec_psi = a_psi - psi * mean_a[np.newaxis, :]
            jump_vec_chi = b_chi - chi * mean_b[np.newaxis, :]
            jump_norm_psi = np.linalg.norm(jump_vec_psi, axis=0)
            jump_norm_chi = np.linalg.norm(jump_vec_chi, axis=0)
            gamma = (jump_norm_psi * jump_norm_chi) / (psi_norm * chi_norm)
            no_jump_psi = (
                u1 @ psi
                + a_psi * (1.0j * mean_b * scenario.dt)[np.newaxis, :]
                + psi * (0.5 * gamma * scenario.dt)[np.newaxis, :]
            )
            no_jump_chi = (
                u2 @ chi
                + b_chi * (1.0j * mean_a * scenario.dt)[np.newaxis, :]
                + chi * (0.5 * gamma * scenario.dt)[np.newaxis, :]
            )

        jump_mask = rng.random(n_samples) < gamma * scenario.dt
        no_jump_mask = ~jump_mask

        if np.any(jump_mask):
            jump_scale_psi = np.sqrt(1.0j) * (psi_norm[jump_mask] / jump_norm_psi[jump_mask])
            jump_scale_chi = np.sqrt(1.0j) * (chi_norm[jump_mask] / jump_norm_chi[jump_mask])
            psi[:, jump_mask] = jump_vec_psi[:, jump_mask] * jump_scale_psi[np.newaxis, :]
            chi[:, jump_mask] = jump_vec_chi[:, jump_mask] * jump_scale_chi[np.newaxis, :]

        if np.any(no_jump_mask):
            psi[:, no_jump_mask] = no_jump_psi[:, no_jump_mask]
            chi[:, no_jump_mask] = no_jump_chi[:, no_jump_mask]

    phi = _stack_product_states(psi, chi, scenario.product_order)
    return psi, chi, phi, np.linalg.norm(phi, axis=0)
