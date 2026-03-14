"""Stochastic solvers for the NV + 13C bath system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.linalg import expm

from .bath_observables import qubit_coherence_element
from .nv_bath_model import NVBathModel


@dataclass(frozen=True)
class BathTrajectoryResult:
    psi: np.ndarray
    chi_list: List[np.ndarray]
    psi_norm: float
    chi_norms: np.ndarray
    jump_count: int
    sx_history: np.ndarray | None = None
    sy_history: np.ndarray | None = None
    sz_history: np.ndarray | None = None
    rho_0m1_history: np.ndarray | None = None


@dataclass(frozen=True)
class BathEnsembleResult:
    n_samples: int
    mean_sx: np.ndarray
    mean_sy: np.ndarray
    mean_sz: np.ndarray
    mean_rho_0m1: np.ndarray
    mean_psi_norm: float
    mean_chi_norms: np.ndarray
    mean_jump_count: float


def _spin_expectation(psi: np.ndarray, op: np.ndarray) -> float:
    """Compute <psi|op|psi> / <psi|psi>."""
    norm_sq = np.real(psi.conj() @ psi)
    if norm_sq < 1e-30:
        return 0.0
    return float(np.real(psi.conj() @ op @ psi) / norm_sq)


def _record_system_histories(
    psi: np.ndarray,
    model: NVBathModel,
    sx_hist: np.ndarray,
    sy_hist: np.ndarray,
    sz_hist: np.ndarray,
    rho_hist: np.ndarray,
    index: int,
) -> None:
    sx_hist[index] = _spin_expectation(psi, model.system_ops[0])
    sy_hist[index] = _spin_expectation(psi, model.system_ops[1])
    sz_hist[index] = _spin_expectation(psi, model.system_ops[2])
    rho_hist[index] = qubit_coherence_element(psi)


def run_bath_jump_trajectory(
    model: NVBathModel,
    rng: np.random.Generator,
    *,
    record_history: bool = False,
) -> BathTrajectoryResult:
    """Run a single Breuer jump trajectory for the NV + bath system.

    At each time step:
    1. Compute rates Gamma_{j,alpha} = ||S_j psi|| * ||B_{j,alpha} chi_alpha|| / (||psi|| * ||chi_alpha||)
    2. Total rate Gamma; jump probability p = Gamma * dt
    3. If jump: select channel (j, alpha) proportional to rates; apply jump operators
    4. If no jump: deterministic propagation with norm-preserving correction
    """
    psi = model.psi0.copy()
    chi_list = [chi.copy() for chi in model.chi0_list]
    n_bath = model.n_bath
    dt = model.dt
    n_steps = model.n_steps

    # Precompute unitaries
    u_nv = expm(-1.0j / model.hbar * model.h_nv * dt)
    u_bath = [expm(-1.0j / model.hbar * model.h_bath[alpha] * dt) for alpha in range(n_bath)]

    # History storage
    if record_history:
        sx_hist = np.zeros(n_steps + 1)
        sy_hist = np.zeros(n_steps + 1)
        sz_hist = np.zeros(n_steps + 1)
        rho_hist = np.zeros(n_steps + 1, dtype=np.complex128)
        _record_system_histories(psi, model, sx_hist, sy_hist, sz_hist, rho_hist, 0)

    jump_count = 0

    for step in range(n_steps):
        psi_norm = np.linalg.norm(psi)

        # Compute all 3*N rates
        rates = np.zeros(3 * n_bath)
        s_psi = [model.system_ops[j] @ psi for j in range(3)]
        s_psi_norms = [np.linalg.norm(s_psi[j]) for j in range(3)]

        for alpha in range(n_bath):
            chi_norm = np.linalg.norm(chi_list[alpha])
            if chi_norm < 1e-30:
                continue
            for j in range(3):
                b_chi = model.bath_ops[alpha][j] @ chi_list[alpha]
                b_chi_norm = np.linalg.norm(b_chi)
                rates[alpha * 3 + j] = (s_psi_norms[j] * b_chi_norm) / (psi_norm * chi_norm)

        gamma_total = np.sum(rates)
        probability = gamma_total * dt

        if rng.random() < probability:
            # Jump: select channel proportional to rates
            channel = rng.choice(3 * n_bath, p=rates / gamma_total)
            alpha_jump = channel // 3
            j_jump = channel % 3

            # Apply jump operators with sqrt(i) phase
            s_j_psi = s_psi[j_jump]
            b_j_chi = model.bath_ops[alpha_jump][j_jump] @ chi_list[alpha_jump]

            psi = np.sqrt(1.0j) * (psi_norm / s_psi_norms[j_jump]) * s_j_psi
            chi_list[alpha_jump] = np.sqrt(1.0j) * (np.linalg.norm(chi_list[alpha_jump]) / np.linalg.norm(b_j_chi)) * b_j_chi
            jump_count += 1
        else:
            # No-jump: deterministic propagation with norm correction
            # Per-bath-spin rates for the correction
            psi = u_nv @ psi + 0.5 * gamma_total * psi * dt
            for alpha in range(n_bath):
                gamma_alpha = sum(rates[alpha * 3 + j] for j in range(3))
                chi_list[alpha] = u_bath[alpha] @ chi_list[alpha] + 0.5 * gamma_alpha * chi_list[alpha] * dt

        if record_history:
            _record_system_histories(psi, model, sx_hist, sy_hist, sz_hist, rho_hist, step + 1)

    chi_norms = np.array([np.linalg.norm(chi) for chi in chi_list])
    result = BathTrajectoryResult(
        psi=psi,
        chi_list=chi_list,
        psi_norm=float(np.linalg.norm(psi)),
        chi_norms=chi_norms,
        jump_count=jump_count,
        sx_history=sx_hist if record_history else None,
        sy_history=sy_hist if record_history else None,
        sz_history=sz_hist if record_history else None,
        rho_0m1_history=rho_hist if record_history else None,
    )

    return result


def run_bath_mean_field_trajectory(
    model: NVBathModel,
    rng: np.random.Generator,
    *,
    record_history: bool = False,
) -> BathTrajectoryResult:
    """Run a mean-field jump trajectory for the NV + bath system.

    Uses deltaA_j = S_j - <S_j>*I and deltaB_{j,alpha} = B_{j,alpha} - <B_{j,alpha}>*I
    for the jump operators, with mean-field drift terms.
    """
    psi = model.psi0.copy()
    chi_list = [chi.copy() for chi in model.chi0_list]
    n_bath = model.n_bath
    dt = model.dt
    n_steps = model.n_steps

    u_nv = expm(-1.0j / model.hbar * model.h_nv * dt)
    u_bath = [expm(-1.0j / model.hbar * model.h_bath[alpha] * dt) for alpha in range(n_bath)]

    eye_s = np.eye(model.system_ops[0].shape[0], dtype=np.complex128)
    eye_b = np.eye(2, dtype=np.complex128)

    if record_history:
        sx_hist = np.zeros(n_steps + 1)
        sy_hist = np.zeros(n_steps + 1)
        sz_hist = np.zeros(n_steps + 1)
        rho_hist = np.zeros(n_steps + 1, dtype=np.complex128)
        _record_system_histories(psi, model, sx_hist, sy_hist, sz_hist, rho_hist, 0)

    jump_count = 0

    for step in range(n_steps):
        psi_norm = np.linalg.norm(psi)

        # Compute mean-field expectations
        mean_s = [_spin_expectation(psi, model.system_ops[j]) for j in range(3)]
        delta_s = [model.system_ops[j] - mean_s[j] * eye_s for j in range(3)]

        # Compute fluctuation operators for bath
        mean_b = []  # mean_b[alpha][j]
        delta_b = []  # delta_b[alpha][j]
        for alpha in range(n_bath):
            mb_alpha = []
            db_alpha = []
            for j in range(3):
                mb = _spin_expectation(chi_list[alpha], model.bath_ops[alpha][j])
                mb_alpha.append(mb)
                db_alpha.append(model.bath_ops[alpha][j] - mb * eye_b)
            mean_b.append(mb_alpha)
            delta_b.append(db_alpha)

        # Compute rates using fluctuation operators
        rates = np.zeros(3 * n_bath)
        delta_s_psi = [delta_s[j] @ psi for j in range(3)]
        delta_s_psi_norms = [np.linalg.norm(delta_s_psi[j]) for j in range(3)]

        for alpha in range(n_bath):
            chi_norm = np.linalg.norm(chi_list[alpha])
            if chi_norm < 1e-30:
                continue
            for j in range(3):
                db_chi = delta_b[alpha][j] @ chi_list[alpha]
                db_chi_norm = np.linalg.norm(db_chi)
                rates[alpha * 3 + j] = (delta_s_psi_norms[j] * db_chi_norm) / (psi_norm * chi_norm)

        gamma_total = np.sum(rates)
        probability = gamma_total * dt

        if rng.random() < probability:
            # Jump using fluctuation operators
            channel = rng.choice(3 * n_bath, p=rates / gamma_total)
            alpha_jump = channel // 3
            j_jump = channel % 3

            ds_psi = delta_s_psi[j_jump]
            db_chi = delta_b[alpha_jump][j_jump] @ chi_list[alpha_jump]

            psi = np.sqrt(1.0j) * (psi_norm / delta_s_psi_norms[j_jump]) * ds_psi
            chi_list[alpha_jump] = np.sqrt(1.0j) * (np.linalg.norm(chi_list[alpha_jump]) / np.linalg.norm(db_chi)) * db_chi
            jump_count += 1
        else:
            # Mean-field drift + deterministic propagation
            # psi += i * sum_j S_j * sum_alpha <B_{j,alpha}> * psi * dt
            mf_drift_psi = np.zeros_like(psi)
            for j in range(3):
                total_mean_b_j = sum(mean_b[alpha][j] for alpha in range(n_bath))
                mf_drift_psi += 1.0j * total_mean_b_j * (model.system_ops[j] @ psi) * dt

            psi = u_nv @ psi + mf_drift_psi + 0.5 * gamma_total * psi * dt

            # chi_alpha += i * sum_j <S_j> * B_{j,alpha} * chi_alpha * dt
            for alpha in range(n_bath):
                gamma_alpha = sum(rates[alpha * 3 + j] for j in range(3))
                mf_drift_chi = np.zeros_like(chi_list[alpha])
                for j in range(3):
                    mf_drift_chi += 1.0j * mean_s[j] * (model.bath_ops[alpha][j] @ chi_list[alpha]) * dt
                chi_list[alpha] = u_bath[alpha] @ chi_list[alpha] + mf_drift_chi + 0.5 * gamma_alpha * chi_list[alpha] * dt

        if record_history:
            _record_system_histories(psi, model, sx_hist, sy_hist, sz_hist, rho_hist, step + 1)

    chi_norms = np.array([np.linalg.norm(chi) for chi in chi_list])
    result = BathTrajectoryResult(
        psi=psi,
        chi_list=chi_list,
        psi_norm=float(np.linalg.norm(psi)),
        chi_norms=chi_norms,
        jump_count=jump_count,
        sx_history=sx_hist if record_history else None,
        sy_history=sy_hist if record_history else None,
        sz_history=sz_hist if record_history else None,
        rho_0m1_history=rho_hist if record_history else None,
    )

    return result


def run_bath_ensemble(
    model: NVBathModel,
    *,
    n_samples: int,
    seed: int,
    solver: str = "jump",
) -> BathEnsembleResult:
    """Run an ensemble of trajectories and average spin expectations."""
    rng = np.random.default_rng(seed)
    n_steps = model.n_steps

    runner = run_bath_jump_trajectory if solver == "jump" else run_bath_mean_field_trajectory

    all_sx = np.zeros((n_samples, n_steps + 1))
    all_sy = np.zeros((n_samples, n_steps + 1))
    all_sz = np.zeros((n_samples, n_steps + 1))
    all_rho_0m1 = np.zeros((n_samples, n_steps + 1), dtype=np.complex128)
    psi_norms = np.zeros(n_samples)
    chi_norms_sum = np.zeros(model.n_bath)
    jump_counts = np.zeros(n_samples)

    for i in range(n_samples):
        trajectory = runner(model, rng, record_history=True)
        if trajectory.sx_history is None or trajectory.sy_history is None or trajectory.sz_history is None:
            raise RuntimeError("Trajectory history missing despite record_history=True.")
        if trajectory.rho_0m1_history is None:
            raise RuntimeError("Qubit coherence history missing despite record_history=True.")

        all_sx[i] = trajectory.sx_history
        all_sy[i] = trajectory.sy_history
        all_sz[i] = trajectory.sz_history
        all_rho_0m1[i] = trajectory.rho_0m1_history
        psi_norms[i] = trajectory.psi_norm
        chi_norms_sum += trajectory.chi_norms
        jump_counts[i] = trajectory.jump_count

    return BathEnsembleResult(
        n_samples=n_samples,
        mean_sx=np.mean(all_sx, axis=0),
        mean_sy=np.mean(all_sy, axis=0),
        mean_sz=np.mean(all_sz, axis=0),
        mean_rho_0m1=np.mean(all_rho_0m1, axis=0),
        mean_psi_norm=float(np.mean(psi_norms)),
        mean_chi_norms=chi_norms_sum / n_samples,
        mean_jump_count=float(np.mean(jump_counts)),
    )
