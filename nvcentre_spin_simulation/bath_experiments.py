"""Experiment runners for the NV + 13C bath simulation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .bath_exact import propagate_exact_bath_observables
from .bath_observables import (
    coherence_amplitude_from_density_element,
    per_bath_coupling_strength,
    summarize_bath_descriptors,
)
from .bath_solvers import BathEnsembleResult, run_bath_ensemble
from .nv_bath_model import NVBathModel, build_nv_bath_model
from .paper_analysis import compute_ramsey_metrics


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_nv_bath_convergence(
    n_bath: int,
    r_min: float,
    r_max: float,
    *,
    B_z: float = 0.0,
    sample_sizes: list[int] | None = None,
    seeds: list[int] | None = None,
    solver: str = "jump",
    dt: float = 1e-2,
    t_max: float = 1.0,
) -> dict[str, Any]:
    """Run convergence study: how does the ensemble average change with sample size."""
    sample_sizes = sample_sizes or [16, 64, 256]
    seeds = seeds or [0, 1, 2, 3]

    model = build_nv_bath_model(n_bath, r_min, r_max, B_z=B_z, dt=dt, t_max=t_max)
    result: dict[str, Any] = {
        "benchmark": "nv-bath-convergence",
        "n_bath": n_bath,
        "r_min": r_min,
        "r_max": r_max,
        "B_z": B_z,
        "solver": solver,
        "dt": dt,
        "t_max": t_max,
        "sample_sizes": sample_sizes,
        "per_sample_size": [],
    }

    for n_samples in sample_sizes:
        per_seed_errors = []
        for seed in seeds:
            ensemble = run_bath_ensemble(model, n_samples=n_samples, seed=seed, solver=solver)
            per_seed_errors.append({
                "seed": seed,
                "mean_psi_norm": ensemble.mean_psi_norm,
                "final_sz": float(ensemble.mean_sz[-1]),
            })
        result["per_sample_size"].append({
            "n_samples": n_samples,
            "per_seed": per_seed_errors,
        })

    return result


def run_nv_bath_decoherence(
    n_bath: int,
    r_min: float,
    r_max: float,
    n_samples: int,
    *,
    B_z: float = 0.0,
    solver: str = "jump",
    seed: int = 42,
    dt: float = 1e-2,
    t_max: float = 1.0,
    nv_state: str = "ms0",
) -> dict[str, Any]:
    """Run decoherence simulation: <S_z>(t) and coherence(t) time series."""
    model = build_nv_bath_model(n_bath, r_min, r_max, B_z=B_z, dt=dt, t_max=t_max, nv_state=nv_state)
    ensemble = run_bath_ensemble(model, n_samples=n_samples, seed=seed, solver=solver)

    times = np.linspace(0, t_max, model.n_steps + 1)
    coherence = np.asarray(coherence_amplitude_from_density_element(ensemble.mean_rho_0m1), dtype=float)

    return {
        "benchmark": "nv-bath-decoherence",
        "n_bath": n_bath,
        "r_min": r_min,
        "r_max": r_max,
        "B_z": B_z,
        "n_samples": n_samples,
        "solver": solver,
        "dt": dt,
        "t_max": t_max,
        "nv_state": model.nv_state_label,
        "times": times.tolist(),
        "mean_sx": ensemble.mean_sx.tolist(),
        "mean_sy": ensemble.mean_sy.tolist(),
        "mean_sz": ensemble.mean_sz.tolist(),
        "coherence": coherence.tolist(),
        "mean_psi_norm": ensemble.mean_psi_norm,
        "mean_chi_norms": ensemble.mean_chi_norms.tolist(),
        "mean_jump_count": ensemble.mean_jump_count,
    }


def run_coupling_vs_distance(
    n_bath: int,
    r_min: float,
    r_max: float,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute coupling strength vs distance for distance-coupling analysis."""
    model = build_nv_bath_model(n_bath, r_min, r_max, seed=seed)
    strengths = per_bath_coupling_strength(model.bath_config)
    distances = model.bath_config.distances

    return {
        "benchmark": "coupling-vs-distance",
        "n_bath": n_bath,
        "r_min": r_min,
        "r_max": r_max,
        "distances": distances.tolist(),
        "coupling_strengths": strengths.tolist(),
    }


def _build_ramsey_record(
    model: NVBathModel,
    ensemble: BathEnsembleResult,
    *,
    solver: str,
    n_samples: int,
    bath_seed: int,
) -> dict[str, Any]:
    times = np.linspace(0.0, model.t_max, model.n_steps + 1)
    coherence = np.asarray(coherence_amplitude_from_density_element(ensemble.mean_rho_0m1), dtype=float)
    coupling_strengths = per_bath_coupling_strength(model.bath_config)
    return {
        "n_bath": model.n_bath,
        "bath_seed": bath_seed,
        "solver": solver,
        "n_samples": n_samples,
        "nv_state": model.nv_state_label,
        "times": times.tolist(),
        "positions": model.bath_config.positions.tolist(),
        "distances": model.bath_config.distances.tolist(),
        "coupling_strengths": coupling_strengths.tolist(),
        "coupling_descriptors": summarize_bath_descriptors(model.bath_config),
        "mean_sx": ensemble.mean_sx.tolist(),
        "mean_sy": ensemble.mean_sy.tolist(),
        "mean_sz": ensemble.mean_sz.tolist(),
        "coherence": coherence.tolist(),
        "mean_psi_norm": ensemble.mean_psi_norm,
        "mean_chi_norms": ensemble.mean_chi_norms.tolist(),
        "mean_jump_count": ensemble.mean_jump_count,
        "ramsey_metrics": compute_ramsey_metrics(times, coherence, ensemble.mean_sz),
    }


def run_ramsey_disorder_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    n_samples: int,
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 0.3,
    nv_state: str = "ramsey-0-1",
    solver: str = "jump",
    trajectory_seed_offset: int = 1000,
) -> dict[str, Any]:
    """Run a disorder scan over bath realizations for short-time Ramsey observables."""
    result: dict[str, Any] = {
        "benchmark": "nv-bath-ramsey-disorder-scan",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "n_samples": n_samples,
        "r_min": r_min,
        "r_max": r_max,
        "B_z": B_z,
        "dt": dt,
        "t_max": t_max,
        "nv_state": nv_state,
        "solver": solver,
        "realizations": [],
    }

    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            model = build_nv_bath_model(
                n_bath,
                r_min,
                r_max,
                B_z=B_z,
                seed=bath_seed,
                dt=dt,
                t_max=t_max,
                nv_state=nv_state,
            )
            ensemble = run_bath_ensemble(
                model,
                n_samples=n_samples,
                seed=trajectory_seed_offset + bath_seed + 100 * n_bath,
                solver=solver,
            )
            result["realizations"].append(
                _build_ramsey_record(
                    model,
                    ensemble,
                    solver=solver,
                    n_samples=n_samples,
                    bath_seed=bath_seed,
                )
            )

    return result


def run_solver_validity_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    jump_samples: int,
    mean_field_samples: int,
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 0.3,
    nv_state: str = "ramsey-0-1",
    exact_n_bath_max: int = 2,
    trajectory_seed_offset: int = 5000,
) -> dict[str, Any]:
    """Run a jump-vs-mean-field validity scan with exact anchors for small baths."""
    result: dict[str, Any] = {
        "benchmark": "nv-bath-solver-validity-scan",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "jump_samples": jump_samples,
        "mean_field_samples": mean_field_samples,
        "r_min": r_min,
        "r_max": r_max,
        "B_z": B_z,
        "dt": dt,
        "t_max": t_max,
        "nv_state": nv_state,
        "realizations": [],
    }

    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            model = build_nv_bath_model(
                n_bath,
                r_min,
                r_max,
                B_z=B_z,
                seed=bath_seed,
                dt=dt,
                t_max=t_max,
                nv_state=nv_state,
            )
            jump = run_bath_ensemble(
                model,
                n_samples=jump_samples,
                seed=trajectory_seed_offset + bath_seed + 100 * n_bath,
                solver="jump",
            )
            mean_field = run_bath_ensemble(
                model,
                n_samples=mean_field_samples,
                seed=trajectory_seed_offset + bath_seed + 200 * n_bath,
                solver="mean_field",
            )

            jump_record = _build_ramsey_record(
                model,
                jump,
                solver="jump",
                n_samples=jump_samples,
                bath_seed=bath_seed,
            )
            mean_field_record = _build_ramsey_record(
                model,
                mean_field,
                solver="mean_field",
                n_samples=mean_field_samples,
                bath_seed=bath_seed,
            )

            jump_coherence = np.array(jump_record["coherence"], dtype=float)
            mean_field_coherence = np.array(mean_field_record["coherence"], dtype=float)
            comparison = {
                "coherence_rmse": float(np.sqrt(np.mean((jump_coherence - mean_field_coherence) ** 2))),
                "final_coherence_gap": float(abs(jump_coherence[-1] - mean_field_coherence[-1])),
                "final_sz_gap": float(abs(jump_record["mean_sz"][-1] - mean_field_record["mean_sz"][-1])),
                "revival_gap": float(
                    abs(
                        jump_record["ramsey_metrics"]["revival_amplitude"]
                        - mean_field_record["ramsey_metrics"]["revival_amplitude"]
                    )
                ),
            }

            exact_payload: dict[str, Any] | None = None
            if n_bath <= exact_n_bath_max:
                exact = propagate_exact_bath_observables(model, max_n_bath=exact_n_bath_max)
                exact_metrics = compute_ramsey_metrics(exact.times, exact.coherence_0m1, exact.mean_sz)
                exact_payload = {
                    "times": exact.times.tolist(),
                    "coherence": exact.coherence_0m1.tolist(),
                    "mean_sz": exact.mean_sz.tolist(),
                    "ramsey_metrics": exact_metrics,
                    "final_state_norm": exact.final_state_norm,
                    "jump_coherence_rmse": float(np.sqrt(np.mean((jump_coherence - exact.coherence_0m1) ** 2))),
                    "mean_field_coherence_rmse": float(np.sqrt(np.mean((mean_field_coherence - exact.coherence_0m1) ** 2))),
                }

            result["realizations"].append(
                {
                    "n_bath": n_bath,
                    "bath_seed": bath_seed,
                    "nv_state": nv_state,
                    "coupling_descriptors": jump_record["coupling_descriptors"],
                    "jump": jump_record,
                    "mean_field": mean_field_record,
                    "comparison": comparison,
                    "exact": exact_payload,
                }
            )

    return result


def save_bath_experiment_json(result: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8")


def save_decoherence_plot(result: dict[str, Any], path: Path) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_", dir="/tmp")
    if "XDG_CACHE_HOME" not in os.environ:
        os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="xdgcache_", dir="/tmp")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = result["times"]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(times, result["mean_sz"], linewidth=1.5, color="#0b6e4f")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel(r"$\langle S_z \rangle$")
    axes[0].set_title("NV spin polarization")

    axes[1].plot(times, result["coherence"], linewidth=1.5, color="#9a3412")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel(r"$|\langle S_+ \rangle|$")
    axes[1].set_title("NV coherence")

    n_bath = result.get("n_bath", "?")
    solver = result.get("solver", "?")
    figure.suptitle(f"NV + {n_bath} 13C bath ({solver})")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
