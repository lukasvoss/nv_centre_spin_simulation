"""Observables for the NV + 13C bath system."""

from __future__ import annotations

from typing import List

import numpy as np

from .bath_geometry import BathConfiguration


def nv_spin_expectations(
    psi: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
) -> tuple[float, float, float]:
    """Compute <S_x>, <S_y>, <S_z> for the NV electronic spin."""
    norm_sq = np.real(psi.conj() @ psi)
    if norm_sq < 1e-30:
        return 0.0, 0.0, 0.0
    ex = float(np.real(psi.conj() @ sx @ psi) / norm_sq)
    ey = float(np.real(psi.conj() @ sy @ psi) / norm_sq)
    ez = float(np.real(psi.conj() @ sz @ psi) / norm_sq)
    return ex, ey, ez


def coherence_signal(psi: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> float:
    """Compute |<S_+>| = sqrt(<S_x>^2 + <S_y>^2), the key decoherence observable."""
    norm_sq = np.real(psi.conj() @ psi)
    if norm_sq < 1e-30:
        return 0.0
    ex = float(np.real(psi.conj() @ sx @ psi) / norm_sq)
    ey = float(np.real(psi.conj() @ sy @ psi) / norm_sq)
    return float(np.sqrt(ex**2 + ey**2))


def qubit_coherence_element(
    psi: np.ndarray,
    *,
    bra_index: int = 1,
    ket_index: int = 2,
) -> complex:
    """Normalized coherence element rho_{bra,ket} for a pure system state."""
    norm_sq = np.real(psi.conj() @ psi)
    if norm_sq < 1e-30:
        return 0.0j
    return complex(psi[bra_index] * np.conj(psi[ket_index]) / norm_sq)


def coherence_amplitude_from_density_element(rho_element: np.ndarray | complex) -> np.ndarray | float:
    """Magnitude of a complex coherence element or time series."""
    return np.abs(rho_element)


def bath_interaction_energy(
    psi: np.ndarray,
    chi_list: List[np.ndarray],
    system_ops: List[np.ndarray],
    bath_ops: List[List[np.ndarray]],
) -> float:
    """Compute total interaction energy <H_I> = sum_{j,alpha} <S_j> * <B_{j,alpha}>."""
    psi_norm_sq = np.real(psi.conj() @ psi)
    if psi_norm_sq < 1e-30:
        return 0.0
    energy = 0.0
    for j in range(len(system_ops)):
        mean_sj = float(np.real(psi.conj() @ system_ops[j] @ psi) / psi_norm_sq)
        for alpha in range(len(chi_list)):
            chi = chi_list[alpha]
            chi_norm_sq = np.real(chi.conj() @ chi)
            if chi_norm_sq < 1e-30:
                continue
            mean_bja = float(np.real(chi.conj() @ bath_ops[alpha][j] @ chi) / chi_norm_sq)
            energy += mean_sj * mean_bja
    return energy


def per_bath_coupling_strength(bath_config: BathConfiguration) -> np.ndarray:
    """Frobenius norm of each coupling tensor for distance-coupling analysis."""
    strengths = np.zeros(bath_config.n_bath)
    for alpha in range(bath_config.n_bath):
        strengths[alpha] = np.linalg.norm(bath_config.coupling_tensors[alpha], ord="fro")
    return strengths


def summarize_bath_descriptors(bath_config: BathConfiguration) -> dict[str, float | None]:
    """Continuous disorder descriptors for screening and validity analyses."""
    strengths = per_bath_coupling_strength(bath_config)
    distances = np.array(bath_config.distances, dtype=float)
    order = np.argsort(strengths)[::-1]
    sorted_strengths = strengths[order]

    g1 = float(sorted_strengths[0]) if sorted_strengths.size else 0.0
    g2 = float(sorted_strengths[1]) if sorted_strengths.size > 1 else 0.0
    total_strength = float(np.sum(sorted_strengths))
    top3_strength = float(np.sum(sorted_strengths[:3]))

    return {
        "largest_coupling": g1,
        "second_largest_coupling": g2,
        "total_coupling": total_strength,
        "concentration_ratio": g1 / total_strength if total_strength > 1e-30 else 0.0,
        "nearest_neighbor_gap": g1 / g2 if g2 > 1e-30 else None,
        "top3_weight": top3_strength / total_strength if total_strength > 1e-30 else 0.0,
        "min_distance": float(np.min(distances)),
        "mean_distance": float(np.mean(distances)),
        "std_distance": float(np.std(distances)),
    }
