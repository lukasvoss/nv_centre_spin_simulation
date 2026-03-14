"""Experiment runners for the interacting-bath NV study."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .bath_observables import coherence_amplitude_from_density_element, summarize_bath_descriptors
from .clustered_breuer import ClusteredEnsembleResult, run_clustered_breuer_ensemble
from .interacting_analysis import compute_sequence_metrics
from .interacting_bath_model import InteractingBathModel, build_interacting_bath_model
from .interacting_exact import propagate_exact_interacting_observables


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


def _sequence_sample_count(solver: str, jump_samples: int, mean_field_samples: int) -> int:
    return jump_samples if solver == "jump" else mean_field_samples


def _summarize_interacting_descriptors(model: InteractingBathModel) -> dict[str, float | None]:
    descriptors = dict(summarize_bath_descriptors(model.base_model.bath_config))
    offdiag = np.abs(np.triu(model.bath_pair_couplings, k=1))
    finite_edges = offdiag[offdiag > 0.0]
    largest_bb = float(np.max(finite_edges)) if finite_edges.size else 0.0
    mean_bb = float(np.mean(finite_edges)) if finite_edges.size else 0.0
    total_bb = float(np.sum(finite_edges))
    largest_central = float(descriptors["largest_coupling"])
    total_central = float(descriptors["total_coupling"])
    descriptors.update(
        {
            "largest_bath_bath_coupling": largest_bb,
            "mean_bath_bath_coupling": mean_bb,
            "total_bath_bath_coupling": total_bb,
            "bath_bath_to_central_ratio": largest_bb / largest_central if largest_central > 1e-30 else None,
            "mean_bath_bath_to_total_central_ratio": mean_bb / total_central if total_central > 1e-30 else None,
        }
    )
    return descriptors


def _build_ensemble_record(
    model: InteractingBathModel,
    ensemble: ClusteredEnsembleResult,
    *,
    solver: str,
    cluster_max_size: int,
    n_samples: int,
) -> dict[str, Any]:
    times = np.linspace(0.0, model.t_max, model.n_steps + 1)
    coherence = np.asarray(coherence_amplitude_from_density_element(ensemble.mean_rho_0m1), dtype=float)
    return {
        "sequence": model.sequence_name,
        "solver": solver,
        "cluster_max_size": cluster_max_size,
        "n_samples": n_samples,
        "times": times.tolist(),
        "coherence": coherence.tolist(),
        "rho_0m1_real": np.real(ensemble.mean_rho_0m1).tolist(),
        "rho_0m1_imag": np.imag(ensemble.mean_rho_0m1).tolist(),
        "mean_sx": ensemble.mean_sx.tolist(),
        "mean_sy": ensemble.mean_sy.tolist(),
        "mean_sz": ensemble.mean_sz.tolist(),
        "mean_factor_norms": ensemble.mean_factor_norms.tolist(),
        "mean_jump_count": ensemble.mean_jump_count,
        "metrics": compute_sequence_metrics(times, coherence, ensemble.mean_sz),
    }


def _build_exact_record(model: InteractingBathModel, *, max_n_bath: int, max_cpmg_n_bath: int) -> dict[str, Any] | None:
    if model.n_bath > max_n_bath:
        return None
    if model.sequence_name.startswith("cpmg-") and model.n_bath > max_cpmg_n_bath:
        return None
    exact = propagate_exact_interacting_observables(
        model,
        max_n_bath=max_n_bath,
        max_cpmg_n_bath=max_cpmg_n_bath,
    )
    return {
        "times": exact.times.tolist(),
        "coherence": exact.coherence_0m1.tolist(),
        "rho_0m1_real": np.real(exact.rho_0m1).tolist(),
        "rho_0m1_imag": np.imag(exact.rho_0m1).tolist(),
        "mean_sx": exact.mean_sx.tolist(),
        "mean_sy": exact.mean_sy.tolist(),
        "mean_sz": exact.mean_sz.tolist(),
        "metrics": compute_sequence_metrics(exact.times, exact.coherence_0m1, exact.mean_sz),
        "final_state_norm": exact.final_state_norm,
    }


def _bootstrap_fingerprint(
    *,
    n_replicates: int,
    model_builder: callable,
    n_samples: int,
    solver: str,
    seed_base: int,
    workers: int,
) -> dict[str, Any]:
    scores = []
    for replicate in range(n_replicates):
        model = model_builder()
        ensemble = run_clustered_breuer_ensemble(
            model,
            n_samples=n_samples,
            seed=seed_base + replicate,
            solver=solver,
            workers=workers,
        )
        times = np.linspace(0.0, model.t_max, model.n_steps + 1)
        coherence = np.asarray(coherence_amplitude_from_density_element(ensemble.mean_rho_0m1), dtype=float)
        metrics = compute_sequence_metrics(times, coherence, ensemble.mean_sz)
        scores.append(metrics["fingerprint_score"])
    scores_array = np.array(scores, dtype=float)
    return {
        "scores": scores_array.tolist(),
        "bootstrap_mean": float(np.mean(scores_array)),
        "bootstrap_lower": float(np.quantile(scores_array, 0.1)),
        "bootstrap_upper": float(np.quantile(scores_array, 0.9)),
    }


def run_crossover_phase_scan(
    *,
    n_bath: int,
    bath_seeds: list[int],
    lambda_values: list[float],
    sequences: list[str],
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    nv_state: str = "ramsey-0-1",
    cluster_sizes: list[int] | None = None,
    solvers: list[str] | None = None,
    jump_samples: int = 128,
    mean_field_samples: int = 128,
    workers: int = 1,
    exact_n_bath_max: int = 6,
    exact_cpmg_n_bath_max: int = 4,
    trajectory_seed_offset: int = 10_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Interaction-crossover scan for exact anchors and clustered approximations."""
    cluster_sizes = cluster_sizes or [1, 2]
    solvers = solvers or ["jump", "mean_field"]

    result: dict[str, Any] = {
        "study": "interaction-crossover-phase-scan",
        "n_bath": n_bath,
        "bath_seeds": bath_seeds,
        "lambda_values": lambda_values,
        "sequences": sequences,
        "r_min": r_min,
        "r_max": r_max,
        "B_z": B_z,
        "dt": dt,
        "t_max": t_max,
        "nv_state": nv_state,
        "cluster_sizes": cluster_sizes,
        "solvers": solvers,
        "records": [],
    }

    for sequence in sequences:
        for bath_seed in bath_seeds:
            for lambda_index, lambda_bb in enumerate(lambda_values):
                exact_model = build_interacting_bath_model(
                    n_bath,
                    r_min,
                    r_max,
                    B_z=B_z,
                    seed=bath_seed,
                    dt=dt,
                    t_max=t_max,
                    nv_state=nv_state,
                    lambda_bb=lambda_bb,
                    cluster_max_size=max(cluster_sizes),
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                exact_record = _build_exact_record(
                    exact_model,
                    max_n_bath=exact_n_bath_max,
                    max_cpmg_n_bath=exact_cpmg_n_bath_max,
                )
                approximations = []
                for cluster_max_size in cluster_sizes:
                    model = build_interacting_bath_model(
                        n_bath,
                        r_min,
                        r_max,
                        B_z=B_z,
                        seed=bath_seed,
                        dt=dt,
                        t_max=t_max,
                        nv_state=nv_state,
                        lambda_bb=lambda_bb,
                        cluster_max_size=cluster_max_size,
                        sequence=sequence,
                        freq_unit_hz=freq_unit_hz,
                    )
                    for solver in solvers:
                        n_samples = _sequence_sample_count(solver, jump_samples, mean_field_samples)
                        ensemble = run_clustered_breuer_ensemble(
                            model,
                            n_samples=n_samples,
                            seed=trajectory_seed_offset + 1000 * bath_seed + 100 * lambda_index + cluster_max_size,
                            solver=solver,
                            workers=workers,
                        )
                        approximation = _build_ensemble_record(
                            model,
                            ensemble,
                            solver=solver,
                            cluster_max_size=cluster_max_size,
                            n_samples=n_samples,
                        )
                        if exact_record is not None:
                            exact_coherence = np.array(exact_record["coherence"], dtype=float)
                            coherence = np.array(approximation["coherence"], dtype=float)
                            approximation["coherence_rmse_to_exact"] = float(np.sqrt(np.mean((coherence - exact_coherence) ** 2)))
                            approximation["fingerprint_gap_to_exact"] = float(
                                abs(approximation["metrics"]["fingerprint_score"] - exact_record["metrics"]["fingerprint_score"])
                            )
                        else:
                            approximation["coherence_rmse_to_exact"] = None
                            approximation["fingerprint_gap_to_exact"] = None
                        approximations.append(approximation)

                result["records"].append(
                    {
                        "sequence": sequence,
                        "bath_seed": bath_seed,
                        "lambda_bb": lambda_bb,
                        "n_bath": n_bath,
                        "descriptors": _summarize_interacting_descriptors(exact_model),
                        "exact": exact_record,
                        "approximations": approximations,
                    }
                )

    return result


def run_cluster_solver_validity_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    sequences: list[str],
    sample_counts: list[int],
    r_min: float,
    r_max: float,
    lambda_bb: float = 1.0,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    nv_state: str = "ramsey-0-1",
    cluster_sizes: list[int] | None = None,
    solvers: list[str] | None = None,
    workers: int = 1,
    exact_n_bath_max: int = 6,
    exact_cpmg_n_bath_max: int = 4,
    trajectory_seed_offset: int = 20_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Exact-anchor validity scan versus cluster size and sample count."""
    cluster_sizes = cluster_sizes or [1, 2]
    solvers = solvers or ["jump", "mean_field"]

    result: dict[str, Any] = {
        "study": "cluster-solver-validity-scan",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "sequences": sequences,
        "sample_counts": sample_counts,
        "lambda_bb": lambda_bb,
        "r_min": r_min,
        "r_max": r_max,
        "B_z": B_z,
        "dt": dt,
        "t_max": t_max,
        "records": [],
    }

    for n_bath in n_bath_values:
        for sequence in sequences:
            for bath_seed in bath_seeds:
                exact_model = build_interacting_bath_model(
                    n_bath,
                    r_min,
                    r_max,
                    B_z=B_z,
                    seed=bath_seed,
                    dt=dt,
                    t_max=t_max,
                    nv_state=nv_state,
                    lambda_bb=lambda_bb,
                    cluster_max_size=max(cluster_sizes),
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                exact_record = _build_exact_record(
                    exact_model,
                    max_n_bath=exact_n_bath_max,
                    max_cpmg_n_bath=exact_cpmg_n_bath_max,
                )
                for sample_count in sample_counts:
                    approximations = []
                    for cluster_max_size in cluster_sizes:
                        model = build_interacting_bath_model(
                            n_bath,
                            r_min,
                            r_max,
                            B_z=B_z,
                            seed=bath_seed,
                            dt=dt,
                            t_max=t_max,
                            nv_state=nv_state,
                            lambda_bb=lambda_bb,
                            cluster_max_size=cluster_max_size,
                            sequence=sequence,
                            freq_unit_hz=freq_unit_hz,
                        )
                        for solver in solvers:
                            ensemble = run_clustered_breuer_ensemble(
                                model,
                                n_samples=sample_count,
                                seed=trajectory_seed_offset + 10_000 * n_bath + 1000 * bath_seed + 100 * sample_count + cluster_max_size,
                                solver=solver,
                                workers=workers,
                            )
                            approximation = _build_ensemble_record(
                                model,
                                ensemble,
                                solver=solver,
                                cluster_max_size=cluster_max_size,
                                n_samples=sample_count,
                            )
                            if exact_record is not None:
                                exact_coherence = np.array(exact_record["coherence"], dtype=float)
                                coherence = np.array(approximation["coherence"], dtype=float)
                                approximation["coherence_rmse_to_exact"] = float(np.sqrt(np.mean((coherence - exact_coherence) ** 2)))
                            else:
                                approximation["coherence_rmse_to_exact"] = None
                            approximations.append(approximation)
                    result["records"].append(
                        {
                            "n_bath": n_bath,
                            "bath_seed": bath_seed,
                            "sequence": sequence,
                            "sample_count": sample_count,
                            "descriptors": _summarize_interacting_descriptors(exact_model),
                            "exact": exact_record,
                            "approximations": approximations,
                        }
                    )

    return result


def run_exact_interaction_sensitivity_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    nv_state: str = "ramsey-0-1",
    exact_n_bath_max: int = 6,
    exact_cpmg_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Exact-only scan of how pulse traces change as bath-bath coupling is turned on."""
    result: dict[str, Any] = {
        "study": "exact-interaction-sensitivity-scan",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "sequences": sequences,
        "lambda_values": lambda_values,
        "r_min": r_min,
        "r_max": r_max,
        "B_z": B_z,
        "dt": dt,
        "t_max": t_max,
        "records": [],
    }

    for n_bath in n_bath_values:
        for sequence in sequences:
            for bath_seed in bath_seeds:
                baseline_model = build_interacting_bath_model(
                    n_bath,
                    r_min,
                    r_max,
                    B_z=B_z,
                    seed=bath_seed,
                    dt=dt,
                    t_max=t_max,
                    nv_state=nv_state,
                    lambda_bb=0.0,
                    cluster_max_size=2,
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                baseline_exact = _build_exact_record(
                    baseline_model,
                    max_n_bath=exact_n_bath_max,
                    max_cpmg_n_bath=exact_cpmg_n_bath_max,
                )
                if baseline_exact is None:
                    continue
                baseline_coherence = np.array(baseline_exact["coherence"], dtype=float)
                baseline_sz = np.array(baseline_exact["mean_sz"], dtype=float)
                baseline_rho_real = np.array(baseline_exact["rho_0m1_real"], dtype=float)
                baseline_rho_imag = np.array(baseline_exact["rho_0m1_imag"], dtype=float)

                for lambda_bb in lambda_values:
                    model = build_interacting_bath_model(
                        n_bath,
                        r_min,
                        r_max,
                        B_z=B_z,
                        seed=bath_seed,
                        dt=dt,
                        t_max=t_max,
                        nv_state=nv_state,
                        lambda_bb=lambda_bb,
                        cluster_max_size=2,
                        sequence=sequence,
                        freq_unit_hz=freq_unit_hz,
                    )
                    exact = _build_exact_record(
                        model,
                        max_n_bath=exact_n_bath_max,
                        max_cpmg_n_bath=exact_cpmg_n_bath_max,
                    )
                    if exact is None:
                        continue
                    coherence = np.array(exact["coherence"], dtype=float)
                    mean_sz = np.array(exact["mean_sz"], dtype=float)
                    rho_real = np.array(exact["rho_0m1_real"], dtype=float)
                    rho_imag = np.array(exact["rho_0m1_imag"], dtype=float)
                    result["records"].append(
                        {
                            "n_bath": n_bath,
                            "bath_seed": bath_seed,
                            "sequence": sequence,
                            "lambda_bb": lambda_bb,
                            "descriptors": _summarize_interacting_descriptors(model),
                            "exact": exact,
                            "sensitivity": {
                                "coherence_rmse_to_lambda0": float(np.sqrt(np.mean((coherence - baseline_coherence) ** 2))),
                                "max_coherence_gap_to_lambda0": float(np.max(np.abs(coherence - baseline_coherence))),
                                "mean_sz_rmse_to_lambda0": float(np.sqrt(np.mean((mean_sz - baseline_sz) ** 2))),
                                "max_real_coherence_gap_to_lambda0": float(np.max(np.abs(rho_real - baseline_rho_real))),
                                "max_imag_coherence_gap_to_lambda0": float(np.max(np.abs(rho_imag - baseline_rho_imag))),
                                "final_real_coherence_gap_to_lambda0": float(abs(rho_real[-1] - baseline_rho_real[-1])),
                                "final_imag_coherence_gap_to_lambda0": float(abs(rho_imag[-1] - baseline_rho_imag[-1])),
                            },
                        }
                    )

    return result


def run_runtime_scaling_scan(
    *,
    n_bath_values: list[int],
    bath_seed: int,
    sequences: list[str],
    sample_count: int,
    r_min: float,
    r_max: float,
    lambda_bb: float = 1.0,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    nv_state: str = "ramsey-0-1",
    cluster_sizes: list[int] | None = None,
    solvers: list[str] | None = None,
    workers: int = 1,
    exact_n_bath_max: int = 6,
    exact_cpmg_n_bath_max: int = 4,
    trajectory_seed_offset: int = 40_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Measure exact and clustered solver runtimes across bath sizes and sequences."""
    cluster_sizes = cluster_sizes or [1, 2]
    solvers = solvers or ["jump", "mean_field"]
    result: dict[str, Any] = {
        "study": "runtime-scaling-scan",
        "n_bath_values": n_bath_values,
        "bath_seed": bath_seed,
        "sequences": sequences,
        "sample_count": sample_count,
        "r_min": r_min,
        "r_max": r_max,
        "lambda_bb": lambda_bb,
        "dt": dt,
        "t_max": t_max,
        "records": [],
    }

    for n_bath in n_bath_values:
        for sequence in sequences:
            exact_model = build_interacting_bath_model(
                n_bath,
                r_min,
                r_max,
                B_z=B_z,
                seed=bath_seed,
                dt=dt,
                t_max=t_max,
                nv_state=nv_state,
                lambda_bb=lambda_bb,
                cluster_max_size=max(cluster_sizes),
                sequence=sequence,
                freq_unit_hz=freq_unit_hz,
            )
            exact_payload = None
            exact_runtime = None
            if n_bath <= exact_n_bath_max and (not sequence.startswith("cpmg-") or n_bath <= exact_cpmg_n_bath_max):
                start = time.perf_counter()
                exact_payload = _build_exact_record(
                    exact_model,
                    max_n_bath=exact_n_bath_max,
                    max_cpmg_n_bath=exact_cpmg_n_bath_max,
                )
                exact_runtime = time.perf_counter() - start

            if exact_payload is not None:
                result["records"].append(
                    {
                        "n_bath": n_bath,
                        "sequence": sequence,
                        "method": "exact",
                        "cluster_max_size": None,
                        "solver": None,
                        "n_samples": None,
                        "runtime_seconds": exact_runtime,
                    }
                )

            for cluster_max_size in cluster_sizes:
                model = build_interacting_bath_model(
                    n_bath,
                    r_min,
                    r_max,
                    B_z=B_z,
                    seed=bath_seed,
                    dt=dt,
                    t_max=t_max,
                    nv_state=nv_state,
                    lambda_bb=lambda_bb,
                    cluster_max_size=cluster_max_size,
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                for solver in solvers:
                    start = time.perf_counter()
                    ensemble = run_clustered_breuer_ensemble(
                        model,
                        n_samples=sample_count,
                        seed=trajectory_seed_offset + 1000 * n_bath + 100 * cluster_max_size + bath_seed,
                        solver=solver,
                        workers=workers,
                    )
                    runtime = time.perf_counter() - start
                    result["records"].append(
                        {
                            "n_bath": n_bath,
                            "sequence": sequence,
                            "method": f"{solver}-cluster-{cluster_max_size}",
                            "cluster_max_size": cluster_max_size,
                            "solver": solver,
                            "n_samples": sample_count,
                            "runtime_seconds": runtime,
                            "final_coherence": float(np.abs(ensemble.mean_rho_0m1[-1])),
                        }
                    )

    return result


def run_echo_fingerprint_screening_study(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    r_min: float,
    r_max: float,
    lambda_bb: float = 1.0,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max_ramsey: float = 2.5,
    t_max_echo: float = 5.0,
    nv_state: str = "ramsey-0-1",
    cluster_max_size: int = 2,
    screening_solver: str = "jump",
    ramsey_samples: int = 128,
    echo_samples: int = 128,
    bootstrap_replicates: int = 5,
    bootstrap_samples: int = 64,
    fingerprint_threshold: float = 0.02,
    workers: int = 1,
    exact_n_bath_max: int = 6,
    exact_cpmg_n_bath_max: int = 4,
    trajectory_seed_offset: int = 30_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Ramsey-to-echo screening study for interacting baths."""
    result: dict[str, Any] = {
        "study": "echo-fingerprint-screening-study",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "r_min": r_min,
        "r_max": r_max,
        "lambda_bb": lambda_bb,
        "B_z": B_z,
        "dt": dt,
        "t_max_ramsey": t_max_ramsey,
        "t_max_echo": t_max_echo,
        "cluster_max_size": cluster_max_size,
        "screening_solver": screening_solver,
        "ramsey_samples": ramsey_samples,
        "echo_samples": echo_samples,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_samples": bootstrap_samples,
        "fingerprint_threshold": fingerprint_threshold,
        "records": [],
    }

    if not bath_seeds:
        return result
    split_seed_threshold = bath_seeds[len(bath_seeds) // 2]

    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            ramsey_model = build_interacting_bath_model(
                n_bath,
                r_min,
                r_max,
                B_z=B_z,
                seed=bath_seed,
                dt=dt,
                t_max=t_max_ramsey,
                nv_state=nv_state,
                lambda_bb=lambda_bb,
                cluster_max_size=cluster_max_size,
                sequence="ramsey",
                freq_unit_hz=freq_unit_hz,
            )
            ramsey_ensemble = run_clustered_breuer_ensemble(
                ramsey_model,
                n_samples=ramsey_samples,
                seed=trajectory_seed_offset + 1000 * n_bath + bath_seed,
                solver=screening_solver,
                workers=workers,
            )
            ramsey_record = _build_ensemble_record(
                ramsey_model,
                ramsey_ensemble,
                solver=screening_solver,
                cluster_max_size=cluster_max_size,
                n_samples=ramsey_samples,
            )

            echo_model = build_interacting_bath_model(
                n_bath,
                r_min,
                r_max,
                B_z=B_z,
                seed=bath_seed,
                dt=dt,
                t_max=t_max_echo,
                nv_state=nv_state,
                lambda_bb=lambda_bb,
                cluster_max_size=cluster_max_size,
                sequence="hahn",
                freq_unit_hz=freq_unit_hz,
            )
            echo_ensemble = run_clustered_breuer_ensemble(
                echo_model,
                n_samples=echo_samples,
                seed=trajectory_seed_offset + 10_000 + 1000 * n_bath + bath_seed,
                solver=screening_solver,
                workers=workers,
            )
            echo_record = _build_ensemble_record(
                echo_model,
                echo_ensemble,
                solver=screening_solver,
                cluster_max_size=cluster_max_size,
                n_samples=echo_samples,
            )
            bootstrap = _bootstrap_fingerprint(
                n_replicates=bootstrap_replicates,
                model_builder=lambda: build_interacting_bath_model(
                    n_bath,
                    r_min,
                    r_max,
                    B_z=B_z,
                    seed=bath_seed,
                    dt=dt,
                    t_max=t_max_echo,
                    nv_state=nv_state,
                    lambda_bb=lambda_bb,
                    cluster_max_size=cluster_max_size,
                    sequence="hahn",
                    freq_unit_hz=freq_unit_hz,
                ),
                n_samples=bootstrap_samples,
                solver=screening_solver,
                seed_base=trajectory_seed_offset + 20_000 + 1000 * n_bath + bath_seed,
                workers=workers,
            )
            exact_echo = _build_exact_record(
                echo_model,
                max_n_bath=exact_n_bath_max,
                max_cpmg_n_bath=exact_cpmg_n_bath_max,
            )
            result["records"].append(
                {
                    "n_bath": n_bath,
                    "bath_seed": bath_seed,
                    "split": "train" if bath_seed < split_seed_threshold else "test",
                    "descriptors": _summarize_interacting_descriptors(ramsey_model),
                    "ramsey": ramsey_record,
                    "hahn": echo_record,
                    "echo_fingerprint": {
                        **bootstrap,
                        "survives": bool(bootstrap["bootstrap_lower"] > fingerprint_threshold),
                    },
                    "exact_hahn": exact_echo,
                }
            )

    return result


def save_interacting_experiment_json(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8")
