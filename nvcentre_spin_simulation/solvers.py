from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .models import ProductStateBenchmark
from .operators import kron_state
from .observables import density_trace, interaction_expectation, state_error


@dataclass(frozen=True)
class TrajectoryResult:
    psi: np.ndarray
    chi: np.ndarray
    phi: np.ndarray
    psi_norm: float
    chi_norm: float
    phi_norm: float


@dataclass(frozen=True)
class EnsembleResult:
    sample_size: int
    mean_phi: np.ndarray
    mean_phi_norm: float
    mean_phi_trace: float
    mean_interaction_expectation: float
    state_error: float
    psi_norm_mean: float
    chi_norm_mean: float
    phi_norm_mean: float


def propagate_exact_state(benchmark: ProductStateBenchmark) -> np.ndarray:
    unitary = expm(-1.0j / benchmark.hbar * benchmark.full_hamiltonian * benchmark.dt)
    phi = benchmark.phi0.copy()
    for _ in range(benchmark.n_steps):
        phi = unitary @ phi
    return phi


def run_jump_trajectory(benchmark: ProductStateBenchmark, rng: np.random.Generator) -> TrajectoryResult:
    psi = benchmark.psi0.copy()
    chi = benchmark.chi0.copy()
    u1 = expm(-1.0j / benchmark.hbar * benchmark.h1 * benchmark.dt)
    u2 = expm(-1.0j / benchmark.hbar * benchmark.h2 * benchmark.dt)

    for _ in range(benchmark.n_steps):
        a_psi = benchmark.a @ psi
        b_chi = benchmark.b @ chi
        gamma = (np.linalg.norm(a_psi) * np.linalg.norm(b_chi)) / (np.linalg.norm(psi) * np.linalg.norm(chi))
        probability = gamma * benchmark.dt

        if rng.random() < probability:
            psi = np.sqrt(1.0j) * (np.linalg.norm(psi) / np.linalg.norm(a_psi)) * a_psi
            chi = np.sqrt(1.0j) * (np.linalg.norm(chi) / np.linalg.norm(b_chi)) * b_chi
        else:
            psi = u1 @ psi + 0.5 * gamma * psi * benchmark.dt
            chi = u2 @ chi + 0.5 * gamma * chi * benchmark.dt

    phi = kron_state(psi, chi)
    return TrajectoryResult(
        psi=psi,
        chi=chi,
        phi=phi,
        psi_norm=float(np.linalg.norm(psi)),
        chi_norm=float(np.linalg.norm(chi)),
        phi_norm=float(np.linalg.norm(phi)),
    )


def run_mean_field_trajectory(benchmark: ProductStateBenchmark, rng: np.random.Generator) -> TrajectoryResult:
    psi = benchmark.psi0.copy()
    chi = benchmark.chi0.copy()
    u1 = expm(-1.0j / benchmark.hbar * benchmark.h1 * benchmark.dt)
    u2 = expm(-1.0j / benchmark.hbar * benchmark.h2 * benchmark.dt)
    identity_a = np.eye(benchmark.a.shape[0], dtype=np.complex128)
    identity_b = np.eye(benchmark.b.shape[0], dtype=np.complex128)

    for _ in range(benchmark.n_steps):
        mean_a = (psi.conj().T @ benchmark.a @ psi) / (psi.conj().T @ psi)
        mean_b = (chi.conj().T @ benchmark.b @ chi) / (chi.conj().T @ chi)
        delta_a = benchmark.a - mean_a * identity_a
        delta_b = benchmark.b - mean_b * identity_b

        delta_a_psi = delta_a @ psi
        delta_b_chi = delta_b @ chi
        gamma = (np.linalg.norm(delta_a_psi) * np.linalg.norm(delta_b_chi)) / (np.linalg.norm(psi) * np.linalg.norm(chi))
        probability = gamma * benchmark.dt

        if rng.random() < probability:
            psi = np.sqrt(1.0j) * (np.linalg.norm(psi) / np.linalg.norm(delta_a_psi)) * delta_a_psi
            chi = np.sqrt(1.0j) * (np.linalg.norm(chi) / np.linalg.norm(delta_b_chi)) * delta_b_chi
        else:
            psi = u1 @ psi + (1.0j * mean_b) * (benchmark.a @ psi) * benchmark.dt + 0.5 * gamma * psi * benchmark.dt
            chi = u2 @ chi + (1.0j * mean_a) * (benchmark.b @ chi) * benchmark.dt + 0.5 * gamma * chi * benchmark.dt

    phi = kron_state(psi, chi)
    return TrajectoryResult(
        psi=psi,
        chi=chi,
        phi=phi,
        psi_norm=float(np.linalg.norm(psi)),
        chi_norm=float(np.linalg.norm(chi)),
        phi_norm=float(np.linalg.norm(phi)),
    )


def _run_ensemble(
    runner,
    benchmark: ProductStateBenchmark,
    *,
    n_samples: int,
    seed: int,
    exact_phi: np.ndarray | None = None,
) -> EnsembleResult:
    if exact_phi is None:
        exact_phi = propagate_exact_state(benchmark)

    rng = np.random.default_rng(seed)
    trajectories = np.zeros((n_samples, benchmark.phi0.shape[0]), dtype=np.complex128)
    psi_norms = np.zeros(n_samples)
    chi_norms = np.zeros(n_samples)
    phi_norms = np.zeros(n_samples)

    for index in range(n_samples):
        trajectory = runner(benchmark, rng)
        trajectories[index] = trajectory.phi
        psi_norms[index] = trajectory.psi_norm
        chi_norms[index] = trajectory.chi_norm
        phi_norms[index] = trajectory.phi_norm

    mean_phi = trajectories.mean(axis=0)
    return EnsembleResult(
        sample_size=n_samples,
        mean_phi=mean_phi,
        mean_phi_norm=float(np.linalg.norm(mean_phi)),
        mean_phi_trace=density_trace(mean_phi),
        mean_interaction_expectation=interaction_expectation(mean_phi, benchmark.interaction_hamiltonian),
        state_error=state_error(mean_phi, exact_phi),
        psi_norm_mean=float(np.mean(psi_norms)),
        chi_norm_mean=float(np.mean(chi_norms)),
        phi_norm_mean=float(np.mean(phi_norms)),
    )


def run_jump_ensemble(benchmark: ProductStateBenchmark, *, n_samples: int, seed: int, exact_phi: np.ndarray | None = None) -> EnsembleResult:
    return _run_ensemble(run_jump_trajectory, benchmark, n_samples=n_samples, seed=seed, exact_phi=exact_phi)


def run_mean_field_ensemble(
    benchmark: ProductStateBenchmark,
    *,
    n_samples: int,
    seed: int,
    exact_phi: np.ndarray | None = None,
) -> EnsembleResult:
    return _run_ensemble(run_mean_field_trajectory, benchmark, n_samples=n_samples, seed=seed, exact_phi=exact_phi)
