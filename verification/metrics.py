from __future__ import annotations

from typing import Iterable

import numpy as np


def trace_metric(phi: np.ndarray) -> float:
    rho = np.outer(phi, phi.conj())
    return float(np.trace(rho).real)


def norm_gap(phi: np.ndarray) -> float:
    return abs(float(np.linalg.norm(phi)) - 1.0)


def summarize_seed_batches(seed_batches: list[dict[str, float]]) -> dict[str, float]:
    keys = [
        "sample_mean_norm",
        "sample_mean_trace",
        "state_error",
        "norm_gap",
        "trace_norm_identity_gap",
        "psi_norm_mean",
        "psi_norm_min",
        "psi_norm_max",
        "chi_norm_mean",
        "chi_norm_min",
        "chi_norm_max",
        "phi_norm_mean",
        "phi_norm_min",
        "phi_norm_max",
    ]
    summary: dict[str, float] = {}
    for key in keys:
        values = [batch[key] for batch in seed_batches]
        summary[f"median_{key}"] = float(np.median(values))
    return summary


def classify_convergence(sample_points: list[dict[str, object]], norm_tolerance: float) -> dict[str, object]:
    first = sample_points[0]["median"]
    last = sample_points[-1]["median"]
    assert isinstance(first, dict)
    assert isinstance(last, dict)

    first_error = float(first["median_state_error"])
    last_error = float(last["median_state_error"])
    error_improvement = float("inf") if last_error == 0 else first_error / last_error
    norm_condition = float(last["median_norm_gap"]) < norm_tolerance
    error_condition = error_improvement >= 2.0

    if error_condition and norm_condition:
        label = "Supports convergence"
    elif error_condition or norm_condition:
        label = "Mixed"
    else:
        label = "Does not support convergence"

    return {
        "label": label,
        "error_improvement_factor": error_improvement,
        "largest_sample_norm_gap": float(last["median_norm_gap"]),
        "conditions": {
            "error_improvement_ge_2x": error_condition,
            "norm_gap_within_tolerance": norm_condition,
        },
    }


def median(values: Iterable[float]) -> float:
    return float(np.median(list(values)))
