"""Experiment runners for the nonequilibrium NV + 13C bath platform."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .bath_observables import summarize_bath_descriptors
from .nonequilibrium_analysis import compute_nonequilibrium_cycle_metrics
from .nonequilibrium_bath_model import (
    MeasurementProtocol,
    NonequilibriumBathModel,
    ResetProtocol,
    build_nonequilibrium_bath_model,
)
from .nonequilibrium_cycles import (
    ExactNonequilibriumCycleResult,
    NonequilibriumCycleEnsembleResult,
    run_clustered_breuer_cycle_ensemble,
    run_exact_nonequilibrium_cycles,
)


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


def _summarize_nonequilibrium_descriptors(model: NonequilibriumBathModel) -> dict[str, float | None]:
    descriptors = dict(summarize_bath_descriptors(model.interacting_model.base_model.bath_config))
    offdiag = np.abs(np.triu(model.interacting_model.bath_pair_couplings, k=1))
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


def _exact_record(exact: ExactNonequilibriumCycleResult) -> dict[str, Any]:
    return {
        "cycle_indices": exact.cycle_indices.tolist(),
        "pre_measurement_mean_sx": exact.pre_measurement_mean_sx.tolist(),
        "pre_measurement_mean_sy": exact.pre_measurement_mean_sy.tolist(),
        "pre_measurement_mean_sz": exact.pre_measurement_mean_sz.tolist(),
        "pre_measurement_rho_0m1_real": np.real(exact.pre_measurement_rho_0m1).tolist(),
        "pre_measurement_rho_0m1_imag": np.imag(exact.pre_measurement_rho_0m1).tolist(),
        "pre_measurement_coherence": exact.pre_measurement_coherence.tolist(),
        "post_cycle_bath_polarization_z": exact.post_cycle_bath_polarization_z.tolist(),
        "post_cycle_bath_entropy_proxy": exact.post_cycle_bath_entropy_proxy.tolist(),
        "post_cycle_bath_correlation_proxy": exact.post_cycle_bath_correlation_proxy.tolist(),
        "post_cycle_cluster_polarizations_z": exact.post_cycle_cluster_polarizations_z.tolist(),
        "post_cycle_bath_entanglement_negativity": exact.post_cycle_bath_entanglement_negativity.tolist(),
        "keep_probability": exact.keep_probability.tolist(),
        "nv_bath_linear_entropy": exact.nv_bath_linear_entropy.tolist() if exact.nv_bath_linear_entropy is not None else None,
        "post_cycle_three_tangle": exact.post_cycle_three_tangle.tolist() if exact.post_cycle_three_tangle is not None else None,
        "post_cycle_min_bipartite_negativity": exact.post_cycle_min_bipartite_negativity.tolist() if exact.post_cycle_min_bipartite_negativity is not None else None,
        "cumulative_log_success_probability": exact.cumulative_log_success_probability,
        "metrics": compute_nonequilibrium_cycle_metrics(
            exact.cycle_indices,
            exact.pre_measurement_coherence,
            exact.post_cycle_bath_polarization_z,
            exact.post_cycle_bath_entropy_proxy,
            exact.keep_probability,
        ),
    }


def _ensemble_record(
    ensemble: NonequilibriumCycleEnsembleResult,
    *,
    solver: str,
    cluster_max_size: int,
    n_samples: int,
) -> dict[str, Any]:
    return {
        "solver": solver,
        "cluster_max_size": cluster_max_size,
        "n_samples": n_samples,
        "cycle_indices": ensemble.cycle_indices.tolist(),
        "pre_measurement_mean_sx": ensemble.pre_measurement_mean_sx.tolist(),
        "pre_measurement_mean_sy": ensemble.pre_measurement_mean_sy.tolist(),
        "pre_measurement_mean_sz": ensemble.pre_measurement_mean_sz.tolist(),
        "pre_measurement_rho_0m1_real": np.real(ensemble.pre_measurement_rho_0m1).tolist(),
        "pre_measurement_rho_0m1_imag": np.imag(ensemble.pre_measurement_rho_0m1).tolist(),
        "pre_measurement_coherence": ensemble.pre_measurement_coherence.tolist(),
        "post_cycle_bath_polarization_z": ensemble.post_cycle_bath_polarization_z.tolist(),
        "post_cycle_bath_entropy_proxy": ensemble.post_cycle_bath_entropy_proxy.tolist(),
        "post_cycle_bath_correlation_proxy": ensemble.post_cycle_bath_correlation_proxy.tolist(),
        "post_cycle_cluster_polarizations_z": ensemble.post_cycle_cluster_polarizations_z.tolist(),
        "post_cycle_bath_entanglement_negativity": ensemble.post_cycle_bath_entanglement_negativity.tolist(),
        "mean_keep_probability": ensemble.mean_keep_probability.tolist(),
        "effective_sample_size": ensemble.effective_sample_size.tolist(),
        "mean_jump_count": ensemble.mean_jump_count.tolist(),
        "metrics": compute_nonequilibrium_cycle_metrics(
            ensemble.cycle_indices,
            ensemble.pre_measurement_coherence,
            ensemble.post_cycle_bath_polarization_z,
            ensemble.post_cycle_bath_entropy_proxy,
            ensemble.mean_keep_probability,
        ),
    }


def _build_model(
    *,
    n_bath: int,
    r_min: float,
    r_max: float,
    B_z: float,
    seed: int,
    dt: float,
    t_max: float,
    sequence: str,
    lambda_bb: float,
    cluster_max_size: int,
    reset_probability: float,
    reset_target_state_label: str,
    prepare_state_label: str,
    measurement_mode: str,
    measurement_outcome_label: str,
    freq_unit_hz: float = 1e5,
) -> NonequilibriumBathModel:
    return build_nonequilibrium_bath_model(
        n_bath,
        r_min,
        r_max,
        B_z=B_z,
        seed=seed,
        dt=dt,
        t_max=t_max,
        sequence=sequence,
        lambda_bb=lambda_bb,
        cluster_max_size=cluster_max_size,
        freq_unit_hz=freq_unit_hz,
        reset_protocol=ResetProtocol(
            target_state_label=reset_target_state_label,
            reset_probability=reset_probability,
        ),
        measurement_protocol=MeasurementProtocol(
            mode=measurement_mode,
            kept_outcome_label=measurement_outcome_label,
        ),
        prepare_state_label=prepare_state_label,
    )


def _window_metrics(
    cycle_indices: np.ndarray,
    pre_measurement_coherence: np.ndarray,
    post_cycle_bath_polarization_z: np.ndarray,
    post_cycle_bath_entropy_proxy: np.ndarray,
    keep_probability: np.ndarray,
    *,
    start: int,
    end: int | None = None,
) -> dict[str, float]:
    sliced_cycle_indices = np.asarray(cycle_indices[start:end], dtype=int)
    if sliced_cycle_indices.size == 0:
        raise ValueError("Metric windows must include at least one cycle.")
    return compute_nonequilibrium_cycle_metrics(
        sliced_cycle_indices,
        np.asarray(pre_measurement_coherence[start:end], dtype=float),
        np.asarray(post_cycle_bath_polarization_z[start:end], dtype=float),
        np.asarray(post_cycle_bath_entropy_proxy[start:end], dtype=float),
        np.asarray(keep_probability[start:end], dtype=float),
    )


def _late_response_score(metrics: dict[str, float]) -> float:
    return float(metrics["polarization_span"] + 0.25 * metrics["nonstationarity_score"])


def _run_nonequilibrium_slice_bundle(
    *,
    label: str,
    r_min: float,
    r_max: float,
    n_bath_values: list[int],
    bath_seeds: list[int],
    inference_bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    reset_probabilities: list[float],
    benchmark_reset_probabilities: list[float],
    n_cycles: int,
    B_z: float,
    dt: float,
    t_max: float,
    metastability_sample_count: int,
    benchmark_sample_count: int,
    inference_sample_count: int,
    cluster_sizes: list[int],
    metastability_cluster_sizes: list[int],
    benchmark_solvers: list[str],
    metastability_solvers: list[str],
    workers: int,
    exact_n_bath_max: int,
    early_cycle_count: int,
    label_quantile: float,
    label_source: str,
    include_inference: bool,
    exact_anchor_enabled: bool,
    index: int,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    benchmark_exact_n_bath_max = exact_n_bath_max if exact_anchor_enabled else 0
    inference_label_source = label_source if exact_anchor_enabled else "jump_cluster_reference"
    metastability = run_metastability_scan(
        n_bath_values=n_bath_values,
        bath_seeds=bath_seeds,
        sequences=sequences,
        lambda_values=lambda_values,
        reset_probabilities=reset_probabilities,
        n_cycles=n_cycles,
        r_min=r_min,
        r_max=r_max,
        B_z=B_z,
        dt=dt,
        t_max=t_max,
        sample_count=metastability_sample_count,
        cluster_sizes=metastability_cluster_sizes,
        solvers=metastability_solvers,
        workers=workers,
        exact_n_bath_max=benchmark_exact_n_bath_max,
        trajectory_seed_offset=150_000 + 10_000 * index,
        freq_unit_hz=freq_unit_hz,
    )
    benchmark = run_breuer_cce_benchmark(
        n_bath_values=n_bath_values,
        bath_seeds=bath_seeds,
        sequences=sequences,
        n_cycles=n_cycles,
        r_min=r_min,
        r_max=r_max,
        lambda_values=lambda_values,
        reset_probabilities=benchmark_reset_probabilities,
        B_z=B_z,
        dt=dt,
        t_max=t_max,
        cluster_sizes=cluster_sizes,
        solvers=benchmark_solvers,
        sample_count=benchmark_sample_count,
        workers=workers,
        exact_n_bath_max=benchmark_exact_n_bath_max,
        trajectory_seed_offset=170_000 + 10_000 * index,
        freq_unit_hz=freq_unit_hz,
    )
    inference = None
    if include_inference:
        inference = run_bath_state_inference_scan(
            n_bath_values=n_bath_values,
            bath_seeds=inference_bath_seeds,
            sequences=sequences,
            lambda_values=lambda_values,
            reset_probabilities=reset_probabilities,
            n_cycles=n_cycles,
            r_min=r_min,
            r_max=r_max,
            B_z=B_z,
            sample_count=inference_sample_count,
            dt=dt,
            t_max=t_max,
            early_cycle_count=early_cycle_count,
            label_quantile=label_quantile,
            label_source=inference_label_source,
            exact_n_bath_max=benchmark_exact_n_bath_max,
            workers=workers,
            trajectory_seed_offset=190_000 + 10_000 * index,
            freq_unit_hz=freq_unit_hz,
        )
    return {
        "label": label,
        "r_min": r_min,
        "r_max": r_max,
        "exact_anchor_enabled": exact_anchor_enabled,
        "metastability_scan": metastability,
        "benchmark_scan": benchmark,
        "inference_scan": inference,
    }


def run_metastability_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    reset_probabilities: list[float],
    n_cycles: int,
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    prepare_state_label: str = "ramsey-0-1",
    reset_target_state_label: str = "ms0",
    measurement_mode: str = "conditioned_projective",
    measurement_outcome_label: str = "ms0",
    cluster_sizes: list[int] | None = None,
    solvers: list[str] | None = None,
    sample_count: int = 64,
    workers: int = 1,
    exact_n_bath_max: int = 4,
    trajectory_seed_offset: int = 50_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    cluster_sizes = cluster_sizes or [1, 2]
    solvers = solvers or ["jump", "mean_field"]

    result: dict[str, Any] = {
        "study": "nonequilibrium-metastability-scan",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "sequences": sequences,
        "lambda_values": lambda_values,
        "reset_probabilities": reset_probabilities,
        "n_cycles": n_cycles,
        "records": [],
    }

    for n_bath in n_bath_values:
        for sequence in sequences:
            for bath_seed in bath_seeds:
                for lambda_index, lambda_bb in enumerate(lambda_values):
                    for reset_index, reset_probability in enumerate(reset_probabilities):
                        model_for_descriptors = _build_model(
                            n_bath=n_bath,
                            r_min=r_min,
                            r_max=r_max,
                            B_z=B_z,
                            seed=bath_seed,
                            dt=dt,
                            t_max=t_max,
                            sequence=sequence,
                            lambda_bb=lambda_bb,
                            cluster_max_size=max(cluster_sizes),
                            reset_probability=reset_probability,
                            reset_target_state_label=reset_target_state_label,
                            prepare_state_label=prepare_state_label,
                            measurement_mode=measurement_mode,
                            measurement_outcome_label=measurement_outcome_label,
                            freq_unit_hz=freq_unit_hz,
                        )
                        exact = None
                        if measurement_mode == "conditioned_projective" and n_bath <= exact_n_bath_max:
                            exact = run_exact_nonequilibrium_cycles(
                                model_for_descriptors,
                                n_cycles=n_cycles,
                                max_n_bath=exact_n_bath_max,
                            )
                        approximations = []
                        for cluster_max_size in cluster_sizes:
                            model = _build_model(
                                n_bath=n_bath,
                                r_min=r_min,
                                r_max=r_max,
                                B_z=B_z,
                                seed=bath_seed,
                                dt=dt,
                                t_max=t_max,
                                sequence=sequence,
                                lambda_bb=lambda_bb,
                                cluster_max_size=cluster_max_size,
                                reset_probability=reset_probability,
                                reset_target_state_label=reset_target_state_label,
                                prepare_state_label=prepare_state_label,
                                measurement_mode=measurement_mode,
                                measurement_outcome_label=measurement_outcome_label,
                                freq_unit_hz=freq_unit_hz,
                            )
                            for solver in solvers:
                                ensemble = run_clustered_breuer_cycle_ensemble(
                                    model,
                                    n_cycles=n_cycles,
                                    n_samples=sample_count,
                                    seed=trajectory_seed_offset + 10_000 * n_bath + 1000 * bath_seed + 100 * lambda_index + 10 * reset_index + cluster_max_size,
                                    solver=solver,
                                    workers=workers,
                                    exact_anchor=False,
                                )
                                approximation = _ensemble_record(
                                    ensemble,
                                    solver=solver,
                                    cluster_max_size=cluster_max_size,
                                    n_samples=sample_count,
                                )
                                if exact is not None:
                                    approximation["coherence_rmse_to_exact"] = float(
                                        np.sqrt(
                                            np.mean(
                                                (
                                                    np.array(approximation["pre_measurement_coherence"], dtype=float)
                                                    - exact.pre_measurement_coherence
                                                )
                                                ** 2
                                            )
                                        )
                                    )
                                    approximation["bath_polarization_rmse_to_exact"] = float(
                                        np.sqrt(
                                            np.mean(
                                                (
                                                    np.array(approximation["post_cycle_bath_polarization_z"], dtype=float)
                                                    - exact.post_cycle_bath_polarization_z
                                                )
                                                ** 2
                                            )
                                        )
                                    )
                                else:
                                    approximation["coherence_rmse_to_exact"] = None
                                    approximation["bath_polarization_rmse_to_exact"] = None
                                approximations.append(approximation)

                        result["records"].append(
                            {
                                "n_bath": n_bath,
                                "bath_seed": bath_seed,
                                "sequence": sequence,
                                "lambda_bb": lambda_bb,
                                "reset_probability": reset_probability,
                                "descriptors": _summarize_nonequilibrium_descriptors(model_for_descriptors),
                                "exact": None if exact is None else _exact_record(exact),
                                "approximations": approximations,
                            }
                        )
    return result


def run_reset_rate_phase_scan(**kwargs: Any) -> dict[str, Any]:
    metastability = run_metastability_scan(**kwargs)
    rows = []
    for record in metastability["records"]:
        approximation = next(
            (item for item in record["approximations"] if item["solver"] == "jump" and item["cluster_max_size"] == 2),
            record["approximations"][0],
        )
        rows.append(
            {
                "sequence": record["sequence"],
                "n_bath": record["n_bath"],
                "bath_seed": record["bath_seed"],
                "lambda_bb": record["lambda_bb"],
                "reset_probability": record["reset_probability"],
                "final_bath_polarization": approximation["metrics"]["final_bath_polarization"],
                "polarization_span": approximation["metrics"]["polarization_span"],
                "metastability_lifetime": approximation["metrics"]["metastability_lifetime"],
            }
        )
    return {
        "study": "nonequilibrium-reset-rate-phase-scan",
        "metastability_scan": metastability,
        "rows": rows,
    }


def run_hyperpolarization_scan(**kwargs: Any) -> dict[str, Any]:
    scan = run_metastability_scan(**kwargs)
    return {
        "study": "nonequilibrium-hyperpolarization-scan",
        "records": scan["records"],
    }


def run_breuer_cce_benchmark(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    sequences: list[str],
    n_cycles: int,
    r_min: float,
    r_max: float,
    lambda_bb: float | None = None,
    lambda_values: list[float] | None = None,
    reset_probabilities: list[float] | None = None,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    prepare_state_label: str = "ramsey-0-1",
    reset_target_state_label: str = "ms0",
    measurement_outcome_label: str = "ms0",
    cluster_sizes: list[int] | None = None,
    solvers: list[str] | None = None,
    sample_count: int = 64,
    workers: int = 1,
    exact_n_bath_max: int = 4,
    trajectory_seed_offset: int = 70_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    cluster_sizes = cluster_sizes or [1, 2, 3]
    solvers = solvers or ["jump", "mean_field"]
    lambda_values = list(lambda_values) if lambda_values is not None else [1.0 if lambda_bb is None else lambda_bb]
    reset_probabilities = list(reset_probabilities) if reset_probabilities is not None else [1.0]
    result = {
        "study": "nonequilibrium-breuer-benchmark",
        "lambda_values": lambda_values,
        "reset_probabilities": reset_probabilities,
        "records": [],
        "notes": {
            "cce_lite_proxy_available": False,
            "comment": "This benchmark currently compares clustered Breuer solvers against exact cycle anchors. A true in-repo CCE-lite benchmark is deferred.",
        },
    }
    for n_bath in n_bath_values:
        for sequence in sequences:
            for bath_seed in bath_seeds:
                for lambda_index, lambda_value in enumerate(lambda_values):
                    for reset_index, reset_probability in enumerate(reset_probabilities):
                        model_for_descriptors = _build_model(
                            n_bath=n_bath,
                            r_min=r_min,
                            r_max=r_max,
                            B_z=B_z,
                            seed=bath_seed,
                            dt=dt,
                            t_max=t_max,
                            sequence=sequence,
                            lambda_bb=lambda_value,
                            cluster_max_size=max(cluster_sizes),
                            reset_probability=reset_probability,
                            reset_target_state_label=reset_target_state_label,
                            prepare_state_label=prepare_state_label,
                            measurement_mode="conditioned_projective",
                            measurement_outcome_label=measurement_outcome_label,
                            freq_unit_hz=freq_unit_hz,
                        )
                        exact = run_exact_nonequilibrium_cycles(
                            model_for_descriptors,
                            n_cycles=n_cycles,
                            max_n_bath=exact_n_bath_max,
                        ) if n_bath <= exact_n_bath_max else None
                        approximations = []
                        for cluster_max_size in cluster_sizes:
                            model = _build_model(
                                n_bath=n_bath,
                                r_min=r_min,
                                r_max=r_max,
                                B_z=B_z,
                                seed=bath_seed,
                                dt=dt,
                                t_max=t_max,
                                sequence=sequence,
                                lambda_bb=lambda_value,
                                cluster_max_size=cluster_max_size,
                                reset_probability=reset_probability,
                                reset_target_state_label=reset_target_state_label,
                                prepare_state_label=prepare_state_label,
                                measurement_mode="conditioned_projective",
                                measurement_outcome_label=measurement_outcome_label,
                                freq_unit_hz=freq_unit_hz,
                            )
                            for solver in solvers:
                                ensemble = run_clustered_breuer_cycle_ensemble(
                                    model,
                                    n_cycles=n_cycles,
                                    n_samples=sample_count,
                                    seed=(
                                        trajectory_seed_offset
                                        + 10_000 * n_bath
                                        + 1000 * bath_seed
                                        + 100 * lambda_index
                                        + 10 * reset_index
                                        + cluster_max_size
                                    ),
                                    solver=solver,
                                    workers=workers,
                                    exact_anchor=False,
                                )
                                approximation = _ensemble_record(
                                    ensemble,
                                    solver=solver,
                                    cluster_max_size=cluster_max_size,
                                    n_samples=sample_count,
                                )
                                if exact is not None:
                                    approximation["coherence_rmse_to_exact"] = float(
                                        np.sqrt(
                                            np.mean(
                                                (
                                                    np.array(approximation["pre_measurement_coherence"], dtype=float)
                                                    - exact.pre_measurement_coherence
                                                )
                                                ** 2
                                            )
                                        )
                                    )
                                    approximation["bath_polarization_rmse_to_exact"] = float(
                                        np.sqrt(
                                            np.mean(
                                                (
                                                    np.array(approximation["post_cycle_bath_polarization_z"], dtype=float)
                                                    - exact.post_cycle_bath_polarization_z
                                                )
                                                ** 2
                                            )
                                        )
                                    )
                                else:
                                    approximation["coherence_rmse_to_exact"] = None
                                    approximation["bath_polarization_rmse_to_exact"] = None
                                approximations.append(approximation)
                        result["records"].append(
                            {
                                "n_bath": n_bath,
                                "bath_seed": bath_seed,
                                "sequence": sequence,
                                "lambda_bb": lambda_value,
                                "reset_probability": reset_probability,
                                "descriptors": _summarize_nonequilibrium_descriptors(model_for_descriptors),
                                "exact": None if exact is None else _exact_record(exact),
                                "approximations": approximations,
                            }
                        )
    return result


def run_bath_state_inference_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    reset_probabilities: list[float],
    n_cycles: int,
    r_min: float,
    r_max: float,
    sample_count: int = 64,
    dt: float = 1e-2,
    t_max: float = 5.0,
    B_z: float = 0.0,
    early_cycle_count: int = 2,
    label_quantile: float = 0.6,
    label_source: str = "exact",
    reference_cluster_max_size: int = 2,
    exact_n_bath_max: int = 4,
    feature_names: list[str] | None = None,
    trajectory_seed_offset: int = 90_000,
    workers: int = 1,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    if early_cycle_count <= 0 or early_cycle_count >= n_cycles:
        raise ValueError("early_cycle_count must be at least 1 and strictly smaller than n_cycles.")
    feature_names = feature_names or [
        "final_coherence",
        "final_bath_polarization",
        "polarization_span",
        "signal_drift",
        "bath_state_change",
        "nonstationarity_score",
        "backflow_score",
        "mean_keep_probability",
    ]
    raw_records = []
    for bath_seed in bath_seeds:
        split = "train" if bath_seed % 2 == 0 else "test"
        for n_bath in n_bath_values:
            for sequence in sequences:
                for lambda_bb in lambda_values:
                    for reset_probability in reset_probabilities:
                        model = _build_model(
                            n_bath=n_bath,
                            r_min=r_min,
                            r_max=r_max,
                            B_z=B_z,
                            seed=bath_seed,
                            dt=dt,
                            t_max=t_max,
                            sequence=sequence,
                            lambda_bb=lambda_bb,
                            cluster_max_size=reference_cluster_max_size,
                            reset_probability=reset_probability,
                            reset_target_state_label="ms0",
                            prepare_state_label="ramsey-0-1",
                            measurement_mode="conditioned_projective",
                            measurement_outcome_label="ms0",
                            freq_unit_hz=freq_unit_hz,
                        )
                        ensemble = run_clustered_breuer_cycle_ensemble(
                            model,
                            n_cycles=n_cycles,
                            n_samples=sample_count,
                            seed=trajectory_seed_offset + 1000 * bath_seed + 100 * n_bath + int(lambda_bb) + int(100 * reset_probability),
                            solver="jump",
                            workers=workers,
                            exact_anchor=False,
                        )
                        early_metrics = _window_metrics(
                            ensemble.cycle_indices,
                            ensemble.pre_measurement_coherence,
                            ensemble.post_cycle_bath_polarization_z,
                            ensemble.post_cycle_bath_entropy_proxy,
                            ensemble.mean_keep_probability,
                            start=0,
                            end=early_cycle_count,
                        )
                        full_metrics = compute_nonequilibrium_cycle_metrics(
                            ensemble.cycle_indices,
                            ensemble.pre_measurement_coherence,
                            ensemble.post_cycle_bath_polarization_z,
                            ensemble.post_cycle_bath_entropy_proxy,
                            ensemble.mean_keep_probability,
                        )
                        reference_source_used = label_source
                        if label_source == "exact" and n_bath <= exact_n_bath_max:
                            exact = run_exact_nonequilibrium_cycles(
                                model,
                                n_cycles=n_cycles,
                                max_n_bath=exact_n_bath_max,
                            )
                            late_metrics = _window_metrics(
                                exact.cycle_indices,
                                exact.pre_measurement_coherence,
                                exact.post_cycle_bath_polarization_z,
                                exact.post_cycle_bath_entropy_proxy,
                                exact.keep_probability,
                                start=early_cycle_count,
                                end=None,
                            )
                        else:
                            reference_source_used = "jump_cluster_reference"
                            late_metrics = _window_metrics(
                                ensemble.cycle_indices,
                                ensemble.pre_measurement_coherence,
                                ensemble.post_cycle_bath_polarization_z,
                                ensemble.post_cycle_bath_entropy_proxy,
                                ensemble.mean_keep_probability,
                                start=early_cycle_count,
                                end=None,
                            )
                        descriptors = _summarize_nonequilibrium_descriptors(model)
                        label_score = _late_response_score(late_metrics)
                        raw_records.append(
                            {
                                "split": split,
                                "n_bath": n_bath,
                                "bath_seed": bath_seed,
                                "sequence": sequence,
                                "lambda_bb": lambda_bb,
                                "reset_probability": reset_probability,
                                "descriptors": descriptors,
                                "early_metrics": early_metrics,
                                "full_metrics": full_metrics,
                                "late_metrics": late_metrics,
                                "label_score": label_score,
                                "label_source_used": reference_source_used,
                            }
                        )

    label_scores = np.array([record["label_score"] for record in raw_records], dtype=float)
    threshold = float(np.quantile(label_scores, label_quantile)) if label_scores.size else 0.0
    records = []
    for record in raw_records:
        labeled = dict(record)
        labeled["label"] = 1 if record["label_score"] >= threshold else 0
        records.append(labeled)

    train_mask = np.array([record["split"] == "train" for record in records], dtype=bool)
    labels = np.array([record["label"] for record in records], dtype=int)
    best_rule = {
        "feature": None,
        "threshold": None,
        "direction": None,
        "train_balanced_accuracy": 0.0,
        "test_balanced_accuracy": 0.0,
    }
    for feature_name in feature_names:
        values = np.array([record["early_metrics"][feature_name] for record in records], dtype=float)
        fit = _fit_single_threshold(values[train_mask], labels[train_mask])
        if fit["threshold"] is None:
            continue
        predictions = (
            (values >= fit["threshold"]).astype(int)
            if fit["direction"] == "ge"
            else (values <= fit["threshold"]).astype(int)
        )
        candidate = {
            "feature": feature_name,
            "threshold": fit["threshold"],
            "direction": fit["direction"],
            "train_balanced_accuracy": _balanced_accuracy(labels[train_mask], predictions[train_mask]),
            "test_balanced_accuracy": _balanced_accuracy(labels[~train_mask], predictions[~train_mask]),
        }
        if candidate["train_balanced_accuracy"] > best_rule["train_balanced_accuracy"]:
            best_rule = candidate

    return {
        "study": "nonequilibrium-bath-state-inference-scan",
        "records": records,
        "summary": {
            "best_rule": best_rule,
            "label_threshold": threshold,
            "label_quantile": label_quantile,
            "label_score_name": "late_response_score",
            "label_source": label_source,
            "early_cycle_count": early_cycle_count,
            "feature_names": feature_names,
            "positive_label_count": int(np.sum(labels)),
            "negative_label_count": int(np.sum(labels == 0)),
        },
    }


def run_nonequilibrium_robustness_scan(
    *,
    slice_specs: list[dict[str, Any]],
    n_bath_values: list[int],
    bath_seeds: list[int],
    inference_bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    reset_probabilities: list[float],
    benchmark_reset_probabilities: list[float] | None = None,
    n_cycles: int = 8,
    B_z: float = 0.0,
    dt: float = 2e-2,
    t_max: float = 5.0,
    metastability_sample_count: int = 16,
    benchmark_sample_count: int = 16,
    inference_sample_count: int = 16,
    cluster_sizes: list[int] | None = None,
    metastability_cluster_sizes: list[int] | None = None,
    benchmark_solvers: list[str] | None = None,
    metastability_solvers: list[str] | None = None,
    workers: int = 1,
    exact_n_bath_max: int = 4,
    early_cycle_count: int = 2,
    label_quantile: float = 0.6,
    label_source: str = "exact",
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    benchmark_reset_probabilities = benchmark_reset_probabilities or [0.25, 1.0]
    cluster_sizes = cluster_sizes or [1, 2, 3]
    metastability_cluster_sizes = metastability_cluster_sizes or [1, 2]
    benchmark_solvers = benchmark_solvers or ["jump", "mean_field"]
    metastability_solvers = metastability_solvers or ["jump"]

    result: dict[str, Any] = {
        "study": "nonequilibrium-robustness-scan",
        "slice_results": [],
    }

    for index, slice_spec in enumerate(slice_specs):
        result["slice_results"].append(
            _run_nonequilibrium_slice_bundle(
                label=str(slice_spec["label"]),
                r_min=float(slice_spec["r_min"]),
                r_max=float(slice_spec["r_max"]),
                n_bath_values=list(slice_spec.get("n_bath_values", n_bath_values)),
                bath_seeds=list(slice_spec.get("bath_seeds", bath_seeds)),
                inference_bath_seeds=list(slice_spec.get("inference_bath_seeds", inference_bath_seeds)),
                sequences=list(slice_spec.get("sequences", sequences)),
                lambda_values=list(slice_spec.get("lambda_values", lambda_values)),
                reset_probabilities=list(slice_spec.get("reset_probabilities", reset_probabilities)),
                benchmark_reset_probabilities=list(slice_spec.get("benchmark_reset_probabilities", benchmark_reset_probabilities)),
                n_cycles=int(slice_spec.get("n_cycles", n_cycles)),
                B_z=float(slice_spec.get("B_z", B_z)),
                dt=float(slice_spec.get("dt", dt)),
                t_max=float(slice_spec.get("t_max", t_max)),
                metastability_sample_count=int(slice_spec.get("metastability_sample_count", metastability_sample_count)),
                benchmark_sample_count=int(slice_spec.get("benchmark_sample_count", benchmark_sample_count)),
                inference_sample_count=int(slice_spec.get("inference_sample_count", inference_sample_count)),
                cluster_sizes=list(slice_spec.get("cluster_sizes", cluster_sizes)),
                metastability_cluster_sizes=list(slice_spec.get("metastability_cluster_sizes", metastability_cluster_sizes)),
                benchmark_solvers=list(slice_spec.get("benchmark_solvers", benchmark_solvers)),
                metastability_solvers=list(slice_spec.get("metastability_solvers", metastability_solvers)),
                workers=workers,
                exact_n_bath_max=exact_n_bath_max,
                early_cycle_count=int(slice_spec.get("early_cycle_count", early_cycle_count)),
                label_quantile=float(slice_spec.get("label_quantile", label_quantile)),
                label_source=str(slice_spec.get("label_source", label_source)),
                include_inference=True,
                exact_anchor_enabled=bool(slice_spec.get("exact_anchor_enabled", True)),
                index=index,
                freq_unit_hz=freq_unit_hz,
            )
        )
    return result


def run_nonequilibrium_paper_dataset(
    *,
    core_slice_specs: list[dict[str, Any]],
    extension_slice_specs: list[dict[str, Any]],
    core_n_bath_values: list[int],
    extension_n_bath_values: list[int],
    bath_seeds: list[int],
    inference_bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    reset_probabilities: list[float],
    benchmark_reset_probabilities: list[float] | None = None,
    n_cycles: int = 8,
    B_z: float = 0.0,
    dt: float = 2e-2,
    t_max: float = 5.0,
    metastability_sample_count: int = 16,
    benchmark_sample_count: int = 16,
    inference_sample_count: int = 16,
    cluster_sizes: list[int] | None = None,
    metastability_cluster_sizes: list[int] | None = None,
    benchmark_solvers: list[str] | None = None,
    metastability_solvers: list[str] | None = None,
    extension_cluster_sizes: list[int] | None = None,
    extension_solvers: list[str] | None = None,
    workers: int = 1,
    exact_n_bath_max: int = 4,
    early_cycle_count: int = 2,
    label_quantile: float = 0.6,
    label_source: str = "exact",
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    benchmark_reset_probabilities = benchmark_reset_probabilities or [0.25, 1.0]
    cluster_sizes = cluster_sizes or [1, 2, 3]
    metastability_cluster_sizes = metastability_cluster_sizes or [1, 2]
    benchmark_solvers = benchmark_solvers or ["jump", "mean_field"]
    metastability_solvers = metastability_solvers or ["jump"]
    extension_cluster_sizes = extension_cluster_sizes or [1, 2]
    extension_solvers = extension_solvers or ["jump", "mean_field"]

    core_robustness = run_nonequilibrium_robustness_scan(
        slice_specs=core_slice_specs,
        n_bath_values=core_n_bath_values,
        bath_seeds=bath_seeds,
        inference_bath_seeds=inference_bath_seeds,
        sequences=sequences,
        lambda_values=lambda_values,
        reset_probabilities=reset_probabilities,
        benchmark_reset_probabilities=benchmark_reset_probabilities,
        n_cycles=n_cycles,
        B_z=B_z,
        dt=dt,
        t_max=t_max,
        metastability_sample_count=metastability_sample_count,
        benchmark_sample_count=benchmark_sample_count,
        inference_sample_count=inference_sample_count,
        cluster_sizes=cluster_sizes,
        metastability_cluster_sizes=metastability_cluster_sizes,
        benchmark_solvers=benchmark_solvers,
        metastability_solvers=metastability_solvers,
        workers=workers,
        exact_n_bath_max=exact_n_bath_max,
        early_cycle_count=early_cycle_count,
        label_quantile=label_quantile,
        label_source=label_source,
        freq_unit_hz=freq_unit_hz,
    )

    extension_slice_results = []
    for index, slice_spec in enumerate(extension_slice_specs):
        extension_slice_results.append(
            _run_nonequilibrium_slice_bundle(
                label=str(slice_spec["label"]),
                r_min=float(slice_spec["r_min"]),
                r_max=float(slice_spec["r_max"]),
                n_bath_values=list(slice_spec.get("n_bath_values", extension_n_bath_values)),
                bath_seeds=list(slice_spec.get("bath_seeds", bath_seeds)),
                inference_bath_seeds=list(slice_spec.get("inference_bath_seeds", inference_bath_seeds)),
                sequences=list(slice_spec.get("sequences", sequences)),
                lambda_values=list(slice_spec.get("lambda_values", lambda_values)),
                reset_probabilities=list(slice_spec.get("reset_probabilities", reset_probabilities)),
                benchmark_reset_probabilities=list(slice_spec.get("benchmark_reset_probabilities", benchmark_reset_probabilities)),
                n_cycles=int(slice_spec.get("n_cycles", n_cycles)),
                B_z=float(slice_spec.get("B_z", B_z)),
                dt=float(slice_spec.get("dt", dt)),
                t_max=float(slice_spec.get("t_max", t_max)),
                metastability_sample_count=int(slice_spec.get("metastability_sample_count", metastability_sample_count)),
                benchmark_sample_count=int(slice_spec.get("benchmark_sample_count", benchmark_sample_count)),
                inference_sample_count=int(slice_spec.get("inference_sample_count", inference_sample_count)),
                cluster_sizes=list(slice_spec.get("cluster_sizes", extension_cluster_sizes)),
                metastability_cluster_sizes=list(slice_spec.get("metastability_cluster_sizes", metastability_cluster_sizes)),
                benchmark_solvers=list(slice_spec.get("benchmark_solvers", extension_solvers)),
                metastability_solvers=list(slice_spec.get("metastability_solvers", metastability_solvers)),
                workers=workers,
                exact_n_bath_max=exact_n_bath_max,
                early_cycle_count=int(slice_spec.get("early_cycle_count", early_cycle_count)),
                label_quantile=float(slice_spec.get("label_quantile", label_quantile)),
                label_source=str(slice_spec.get("label_source", label_source)),
                include_inference=bool(slice_spec.get("include_inference", False)),
                exact_anchor_enabled=bool(slice_spec.get("exact_anchor_enabled", False)),
                index=100 + index,
                freq_unit_hz=freq_unit_hz,
            )
        )

    return {
        "study": "nonequilibrium-paper-dataset",
        "config": {
            "core_n_bath_values": core_n_bath_values,
            "extension_n_bath_values": extension_n_bath_values,
            "bath_seeds": bath_seeds,
            "inference_bath_seeds": inference_bath_seeds,
            "sequences": sequences,
            "lambda_values": lambda_values,
            "reset_probabilities": reset_probabilities,
            "benchmark_reset_probabilities": benchmark_reset_probabilities,
            "n_cycles": n_cycles,
            "B_z": B_z,
            "dt": dt,
            "t_max": t_max,
            "metastability_sample_count": metastability_sample_count,
            "benchmark_sample_count": benchmark_sample_count,
            "inference_sample_count": inference_sample_count,
            "cluster_sizes": cluster_sizes,
            "metastability_cluster_sizes": metastability_cluster_sizes,
            "extension_cluster_sizes": extension_cluster_sizes,
            "exact_n_bath_max": exact_n_bath_max,
            "early_cycle_count": early_cycle_count,
            "label_quantile": label_quantile,
            "label_source": label_source,
            "freq_unit_hz": freq_unit_hz,
        },
        "core_robustness_scan": core_robustness,
        "extension_slice_results": extension_slice_results,
    }


def run_nonequilibrium_scaling_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    reset_probabilities: list[float],
    cluster_sizes: list[int],
    n_cycles: int,
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 2e-2,
    t_max: float = 5.0,
    sample_count: int = 16,
    solvers: list[str] | None = None,
    workers: int = 1,
    trajectory_seed_offset: int = 240_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    solvers = solvers or ["jump", "mean_field"]
    rows = []
    for n_bath in n_bath_values:
        for sequence in sequences:
            for bath_seed in bath_seeds:
                for lambda_index, lambda_bb in enumerate(lambda_values):
                    for reset_index, reset_probability in enumerate(reset_probabilities):
                        for cluster_max_size in cluster_sizes:
                            model = _build_model(
                                n_bath=n_bath,
                                r_min=r_min,
                                r_max=r_max,
                                B_z=B_z,
                                seed=bath_seed,
                                dt=dt,
                                t_max=t_max,
                                sequence=sequence,
                                lambda_bb=lambda_bb,
                                cluster_max_size=cluster_max_size,
                                reset_probability=reset_probability,
                                reset_target_state_label="ms0",
                                prepare_state_label="ramsey-0-1",
                                measurement_mode="conditioned_projective",
                                measurement_outcome_label="ms0",
                                freq_unit_hz=freq_unit_hz,
                            )
                            for solver in solvers:
                                start = time.perf_counter()
                                ensemble = run_clustered_breuer_cycle_ensemble(
                                    model,
                                    n_cycles=n_cycles,
                                    n_samples=sample_count,
                                    seed=(
                                        trajectory_seed_offset
                                        + 10_000 * n_bath
                                        + 1000 * bath_seed
                                        + 100 * lambda_index
                                        + 10 * reset_index
                                        + cluster_max_size
                                    ),
                                    solver=solver,
                                    workers=workers,
                                    exact_anchor=False,
                                )
                                elapsed_seconds = float(time.perf_counter() - start)
                                metrics = compute_nonequilibrium_cycle_metrics(
                                    ensemble.cycle_indices,
                                    ensemble.pre_measurement_coherence,
                                    ensemble.post_cycle_bath_polarization_z,
                                    ensemble.post_cycle_bath_entropy_proxy,
                                    ensemble.mean_keep_probability,
                                )
                                rows.append(
                                    {
                                        "n_bath": n_bath,
                                        "bath_seed": bath_seed,
                                        "sequence": sequence,
                                        "lambda_bb": lambda_bb,
                                        "reset_probability": reset_probability,
                                        "cluster_max_size": cluster_max_size,
                                        "solver": solver,
                                        "n_cycles": n_cycles,
                                        "n_samples": sample_count,
                                        "elapsed_seconds": elapsed_seconds,
                                        "seconds_per_sample": elapsed_seconds / sample_count,
                                        "effective_sample_size_final": float(ensemble.effective_sample_size[-1]),
                                        "final_coherence": float(metrics["final_coherence"]),
                                        "final_bath_polarization": float(metrics["final_bath_polarization"]),
                                    }
                                )
    return {
        "study": "nonequilibrium-scaling-scan",
        "rows": rows,
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "sequences": sequences,
        "lambda_values": lambda_values,
        "reset_probabilities": reset_probabilities,
        "cluster_sizes": cluster_sizes,
        "solvers": solvers,
        "n_cycles": n_cycles,
        "sample_count": sample_count,
    }


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    positives = y_true == 1
    negatives = y_true == 0
    tpr = float(np.mean(y_pred[positives] == 1)) if np.any(positives) else 0.0
    tnr = float(np.mean(y_pred[negatives] == 0)) if np.any(negatives) else 0.0
    return 0.5 * (tpr + tnr)


def _fit_single_threshold(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, Any]:
    finite_mask = np.isfinite(x_train)
    x_train = x_train[finite_mask]
    y_train = y_train[finite_mask]
    if x_train.size < 4:
        return {"threshold": None, "direction": None}
    thresholds = np.unique(np.quantile(x_train, np.linspace(0.15, 0.85, 15)))
    best = {"threshold": None, "direction": None, "score": -1.0}
    for direction in ("ge", "le"):
        for threshold in thresholds:
            prediction = (x_train >= threshold).astype(int) if direction == "ge" else (x_train <= threshold).astype(int)
            score = _balanced_accuracy(y_train, prediction)
            if score > best["score"]:
                best = {"threshold": float(threshold), "direction": direction, "score": score}
    return best


def run_pulse_sequence_drift_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    sequences: list[str],
    lambda_values: list[float],
    reset_probabilities: list[float],
    n_cycles: int,
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    sample_count: int = 64,
    cluster_max_size: int = 2,
    solver: str = "jump",
    workers: int = 1,
    exact_n_bath_max: int = 4,
    trajectory_seed_offset: int = 300_000,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Sweep pulse sequences to compare drift patterns across CPMG orders."""
    records = []
    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            for lambda_index, lambda_bb in enumerate(lambda_values):
                for reset_index, reset_probability in enumerate(reset_probabilities):
                    sequence_results = []
                    for sequence in sequences:
                        model = _build_model(
                            n_bath=n_bath,
                            r_min=r_min,
                            r_max=r_max,
                            B_z=B_z,
                            seed=bath_seed,
                            dt=dt,
                            t_max=t_max,
                            sequence=sequence,
                            lambda_bb=lambda_bb,
                            cluster_max_size=cluster_max_size,
                            reset_probability=reset_probability,
                            reset_target_state_label="ms0",
                            prepare_state_label="ramsey-0-1",
                            measurement_mode="conditioned_projective",
                            measurement_outcome_label="ms0",
                            freq_unit_hz=freq_unit_hz,
                        )
                        ensemble = run_clustered_breuer_cycle_ensemble(
                            model,
                            n_cycles=n_cycles,
                            n_samples=sample_count,
                            seed=(
                                trajectory_seed_offset
                                + 10_000 * n_bath
                                + 1000 * bath_seed
                                + 100 * lambda_index
                                + 10 * reset_index
                            ),
                            solver=solver,
                            workers=workers,
                            exact_anchor=False,
                        )
                        exact = None
                        if n_bath <= exact_n_bath_max:
                            exact = run_exact_nonequilibrium_cycles(
                                model, n_cycles=n_cycles, max_n_bath=exact_n_bath_max
                            )
                        sequence_results.append({
                            "sequence": sequence,
                            "cycle_indices": ensemble.cycle_indices.tolist(),
                            "post_cycle_bath_polarization_z": ensemble.post_cycle_bath_polarization_z.tolist(),
                            "pre_measurement_coherence": ensemble.pre_measurement_coherence.tolist(),
                            "post_cycle_bath_entanglement_negativity": ensemble.post_cycle_bath_entanglement_negativity.tolist(),
                            "metrics": compute_nonequilibrium_cycle_metrics(
                                ensemble.cycle_indices,
                                ensemble.pre_measurement_coherence,
                                ensemble.post_cycle_bath_polarization_z,
                                ensemble.post_cycle_bath_entropy_proxy,
                                ensemble.mean_keep_probability,
                            ),
                            "exact_post_cycle_bath_polarization_z": (
                                exact.post_cycle_bath_polarization_z.tolist() if exact is not None else None
                            ),
                            "exact_pre_measurement_coherence": (
                                exact.pre_measurement_coherence.tolist() if exact is not None else None
                            ),
                            "exact_post_cycle_bath_entanglement_negativity": (
                                exact.post_cycle_bath_entanglement_negativity.tolist() if exact is not None else None
                            ),
                            "exact_nv_bath_linear_entropy": (
                                exact.nv_bath_linear_entropy.tolist() if exact is not None and exact.nv_bath_linear_entropy is not None else None
                            ),
                        })
                    records.append({
                        "n_bath": n_bath,
                        "bath_seed": bath_seed,
                        "lambda_bb": lambda_bb,
                        "reset_probability": reset_probability,
                        "sequence_results": sequence_results,
                    })
    return {
        "study": "nonequilibrium-pulse-sequence-drift-scan",
        "sequences": sequences,
        "n_bath_values": n_bath_values,
        "records": records,
    }


def run_disorder_averaged_coherence_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    lambda_values: list[float],
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    cluster_sizes: list[int] | None = None,
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Single-cycle coherence traces for disorder-averaged stretched-exponential fits."""
    from .interacting_bath_model import build_interacting_bath_model
    from .interacting_exact import propagate_exact_interacting_observables

    cluster_sizes = cluster_sizes or [1, 2]
    records = []
    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            for lambda_bb in lambda_values:
                seed_records: dict[str, Any] = {
                    "n_bath": n_bath,
                    "bath_seed": bath_seed,
                    "lambda_bb": lambda_bb,
                    "exact": None,
                    "approximations": [],
                }
                if n_bath <= exact_n_bath_max:
                    model_exact = build_interacting_bath_model(
                        n_bath, r_min, r_max,
                        B_z=B_z, seed=bath_seed,
                        dt=dt, t_max=t_max,
                        lambda_bb=lambda_bb,
                        cluster_max_size=max(cluster_sizes),
                        sequence=sequence,
                        freq_unit_hz=freq_unit_hz,
                    )
                    exact = propagate_exact_interacting_observables(
                        model_exact, max_n_bath=exact_n_bath_max,
                    )
                    seed_records["exact"] = {
                        "times": exact.times.tolist(),
                        "coherence": exact.coherence_0m1.tolist(),
                    }
                for cluster_max_size in cluster_sizes:
                    from .clustered_breuer import run_clustered_breuer_ensemble
                    model_approx = build_interacting_bath_model(
                        n_bath, r_min, r_max,
                        B_z=B_z, seed=bath_seed,
                        dt=dt, t_max=t_max,
                        lambda_bb=lambda_bb,
                        cluster_max_size=cluster_max_size,
                        sequence=sequence,
                        freq_unit_hz=freq_unit_hz,
                    )
                    ensemble = run_clustered_breuer_ensemble(
                        model_approx,
                        n_samples=64,
                        seed=400_000 + 1000 * bath_seed + 100 * n_bath + int(10 * lambda_bb),
                        solver="jump",
                        workers=1,
                    )
                    approx_times = np.linspace(0.0, model_approx.t_max, model_approx.n_steps + 1)
                    seed_records["approximations"].append({
                        "cluster_max_size": cluster_max_size,
                        "times": approx_times.tolist(),
                        "coherence": np.abs(ensemble.mean_rho_0m1).tolist(),
                    })
                records.append(seed_records)
    return {
        "study": "nonequilibrium-disorder-averaged-coherence-scan",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "lambda_values": lambda_values,
        "sequence": sequence,
        "cluster_sizes": cluster_sizes,
        "dt": dt,
        "t_max": t_max,
        "records": records,
    }


def run_trajectory_convergence_scan(
    *,
    n_bath: int,
    bath_seed: int,
    sample_counts: list[int],
    n_repeats: int,
    n_cycles: int,
    r_min: float,
    r_max: float,
    lambda_bb: float = 1.0,
    dt: float = 0.05,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    cluster_max_size: int = 2,
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Run trajectory convergence study: vary sample count, repeat for statistics."""
    records = []
    for sample_count in sample_counts:
        repeat_records = []
        for repeat_idx in range(n_repeats):
            model = build_nonequilibrium_bath_model(
                n_bath, r_min, r_max,
                seed=bath_seed, dt=dt, t_max=t_max,
                lambda_bb=lambda_bb, cluster_max_size=cluster_max_size,
                sequence=sequence, freq_unit_hz=freq_unit_hz,
                reset_protocol=ResetProtocol(reset_probability=1.0),
                measurement_protocol=MeasurementProtocol(
                    mode="conditioned_projective", kept_outcome_label="ms0",
                ),
            )
            traj_seed = 500_000 + 1000 * repeat_idx + sample_count
            ensemble = run_clustered_breuer_cycle_ensemble(
                model, n_cycles=n_cycles, n_samples=sample_count,
                seed=traj_seed, solver="jump",
            )
            final_pol = float(ensemble.post_cycle_bath_polarization_z[-1])
            final_coh = float(ensemble.pre_measurement_coherence[-1])
            peak_neg = float(np.max(ensemble.post_cycle_bath_entanglement_negativity))
            repeat_records.append({
                "repeat": repeat_idx,
                "final_polarization": final_pol,
                "final_coherence": final_coh,
                "peak_negativity": peak_neg,
            })
        records.append({
            "sample_count": sample_count,
            "repeats": repeat_records,
            "mean_final_polarization": float(np.mean([r["final_polarization"] for r in repeat_records])),
            "std_final_polarization": float(np.std([r["final_polarization"] for r in repeat_records])),
            "mean_final_coherence": float(np.mean([r["final_coherence"] for r in repeat_records])),
            "std_final_coherence": float(np.std([r["final_coherence"] for r in repeat_records])),
            "mean_peak_negativity": float(np.mean([r["peak_negativity"] for r in repeat_records])),
            "std_peak_negativity": float(np.std([r["peak_negativity"] for r in repeat_records])),
        })
    return {
        "study": "trajectory-convergence",
        "n_bath": n_bath,
        "bath_seed": bath_seed,
        "sample_counts": sample_counts,
        "n_repeats": n_repeats,
        "n_cycles": n_cycles,
        "records": records,
    }


def run_null_model_entanglement_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    coupling_scales: list[float],
    n_cycles: int,
    r_min: float,
    r_max: float,
    lambda_bb: float = 1.0,
    dt: float = 0.05,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Run entanglement scan with and without NV-bath coupling (null model control)."""
    from .nonequilibrium_cycles import run_exact_nonequilibrium_cycles

    records = []
    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            for scale in coupling_scales:
                model = build_nonequilibrium_bath_model(
                    n_bath, r_min, r_max,
                    seed=bath_seed, dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb, cluster_max_size=max(1, n_bath),
                    sequence=sequence, freq_unit_hz=freq_unit_hz,
                    nv_bath_coupling_scale=scale,
                    reset_protocol=ResetProtocol(reset_probability=1.0),
                    measurement_protocol=MeasurementProtocol(
                        mode="conditioned_projective", kept_outcome_label="ms0",
                    ),
                )
                if n_bath <= exact_n_bath_max:
                    exact = run_exact_nonequilibrium_cycles(
                        model, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
                    )
                    negativities = exact.post_cycle_bath_entanglement_negativity.tolist()
                    polarizations = exact.post_cycle_bath_polarization_z.tolist()
                else:
                    ensemble = run_clustered_breuer_cycle_ensemble(
                        model, n_cycles=n_cycles, n_samples=64,
                        seed=600_000 + bath_seed, solver="jump",
                    )
                    negativities = ensemble.post_cycle_bath_entanglement_negativity.tolist()
                    polarizations = ensemble.post_cycle_bath_polarization_z.tolist()
                records.append({
                    "n_bath": n_bath,
                    "bath_seed": bath_seed,
                    "coupling_scale": scale,
                    "negativities": negativities,
                    "polarizations": polarizations,
                    "peak_negativity": float(np.max(negativities)),
                    "mean_negativity": float(np.mean(negativities)),
                })
    return {
        "study": "null-model-entanglement",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "coupling_scales": coupling_scales,
        "n_cycles": n_cycles,
        "records": records,
    }


def run_cluster_convergence_scan(
    *,
    n_bath_values: list[int],
    cluster_sizes: list[int],
    bath_seeds: list[int],
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    lambda_bb: float = 1.0,
    n_samples: int = 64,
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Sweep cluster sizes k for each N, compare T2(k)/T2(exact)."""
    from .interacting_bath_model import build_interacting_bath_model
    from .interacting_exact import propagate_exact_interacting_observables
    from .clustered_breuer import run_clustered_breuer_ensemble
    from .nonequilibrium_analysis import fit_stretched_exponential

    records = []
    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            exact_t2 = None
            if n_bath <= exact_n_bath_max:
                model_exact = build_interacting_bath_model(
                    n_bath, r_min, r_max,
                    B_z=B_z, seed=bath_seed,
                    dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb,
                    cluster_max_size=max(cluster_sizes),
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                exact = propagate_exact_interacting_observables(
                    model_exact, max_n_bath=exact_n_bath_max,
                )
                times = exact.times
                fit = fit_stretched_exponential(times, exact.coherence_0m1)
                exact_t2 = fit["T2"]

            for k in cluster_sizes:
                if k > n_bath:
                    continue
                model_approx = build_interacting_bath_model(
                    n_bath, r_min, r_max,
                    B_z=B_z, seed=bath_seed,
                    dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb,
                    cluster_max_size=k,
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                ensemble = run_clustered_breuer_ensemble(
                    model_approx,
                    n_samples=n_samples,
                    seed=700_000 + 1000 * bath_seed + 100 * n_bath + k,
                    solver="jump",
                    workers=1,
                )
                approx_times = np.linspace(0.0, model_approx.t_max, model_approx.n_steps + 1)
                approx_coherence = np.abs(ensemble.mean_rho_0m1)
                fit_approx = fit_stretched_exponential(approx_times, approx_coherence)
                t2_ratio = None
                if exact_t2 is not None and np.isfinite(exact_t2) and exact_t2 > 1e-30 and np.isfinite(fit_approx["T2"]):
                    t2_ratio = fit_approx["T2"] / exact_t2
                records.append({
                    "n_bath": n_bath,
                    "bath_seed": bath_seed,
                    "cluster_max_size": k,
                    "exact_t2": exact_t2,
                    "approx_t2": fit_approx["T2"],
                    "approx_n": fit_approx["n"],
                    "t2_ratio": t2_ratio,
                })
    return {
        "study": "cluster-convergence",
        "n_bath_values": n_bath_values,
        "cluster_sizes": cluster_sizes,
        "bath_seeds": bath_seeds,
        "records": records,
    }


def run_multi_sequence_coherence_scan(
    *,
    sequences: list[str],
    n_bath_values: list[int],
    bath_seeds: list[int],
    lambda_values: list[float],
    r_min: float,
    r_max: float,
    B_z: float = 0.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    cluster_sizes: list[int] | None = None,
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Run coherence study for multiple sequences, collect fits per sequence."""
    from .nonequilibrium_analysis import fit_stretched_exponential

    records = []
    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            for lambda_bb in lambda_values:
                seq_results = []
                for seq in sequences:
                    scan = run_disorder_averaged_coherence_scan(
                        n_bath_values=[n_bath],
                        bath_seeds=[bath_seed],
                        lambda_values=[lambda_bb],
                        r_min=r_min,
                        r_max=r_max,
                        B_z=B_z,
                        dt=dt,
                        t_max=t_max,
                        sequence=seq,
                        cluster_sizes=cluster_sizes,
                        exact_n_bath_max=exact_n_bath_max,
                        freq_unit_hz=freq_unit_hz,
                    )
                    rec = scan["records"][0] if scan["records"] else {}
                    fit_data = None
                    if rec.get("exact") is not None:
                        times = np.array(rec["exact"]["times"], dtype=float)
                        coherence = np.array(rec["exact"]["coherence"], dtype=float)
                        fit_data = fit_stretched_exponential(times, coherence)
                    elif rec.get("approximations"):
                        approx = rec["approximations"][0]
                        times = np.array(approx["times"], dtype=float)
                        coherence = np.array(approx["coherence"], dtype=float)
                        fit_data = fit_stretched_exponential(times, coherence)
                    seq_results.append({
                        "sequence": seq,
                        "fit": _jsonable(fit_data) if fit_data else None,
                        "record": rec,
                    })
                records.append({
                    "n_bath": n_bath,
                    "bath_seed": bath_seed,
                    "lambda_bb": lambda_bb,
                    "sequence_results": seq_results,
                })
    return {
        "study": "multi-sequence-coherence",
        "sequences": sequences,
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "lambda_values": lambda_values,
        "records": records,
    }


def run_pycce_benchmark_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    gcce_orders: list[int],
    sequence: str = "ramsey",
    r_min: float = 5.0,
    r_max: float = 15.0,
    B_z: float = 0.05,
    dt: float = 1e-2,
    t_max: float = 5.0,
    lambda_bb: float = 1.0,
    cluster_sizes: list[int] | None = None,
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Run exact vs clustered Breuer vs gCCE comparison."""
    from .interacting_bath_model import build_interacting_bath_model
    from .interacting_exact import propagate_exact_interacting_observables
    from .clustered_breuer import run_clustered_breuer_ensemble
    from .nonequilibrium_analysis import fit_stretched_exponential

    cluster_sizes = cluster_sizes or [1, 2]
    records = []
    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            rec: dict[str, Any] = {
                "n_bath": n_bath,
                "bath_seed": bath_seed,
                "exact": None,
                "approximations": [],
                "pycce": None,
            }
            # Exact
            if n_bath <= exact_n_bath_max:
                model_exact = build_interacting_bath_model(
                    n_bath, r_min, r_max,
                    B_z=B_z, seed=bath_seed,
                    dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb,
                    cluster_max_size=max(cluster_sizes),
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                exact = propagate_exact_interacting_observables(
                    model_exact, max_n_bath=exact_n_bath_max,
                )
                fit = fit_stretched_exponential(exact.times, exact.coherence_0m1)
                rec["exact"] = {
                    "times": exact.times.tolist(),
                    "coherence": exact.coherence_0m1.tolist(),
                    "fit": _jsonable(fit),
                }
            # Clustered Breuer
            for k in cluster_sizes:
                if k > n_bath:
                    continue
                model_approx = build_interacting_bath_model(
                    n_bath, r_min, r_max,
                    B_z=B_z, seed=bath_seed,
                    dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb,
                    cluster_max_size=k,
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                ensemble = run_clustered_breuer_ensemble(
                    model_approx,
                    n_samples=64,
                    seed=800_000 + 1000 * bath_seed + 100 * n_bath + k,
                    solver="jump",
                    workers=1,
                )
                approx_times = np.linspace(0.0, model_approx.t_max, model_approx.n_steps + 1)
                approx_coherence = np.abs(ensemble.mean_rho_0m1)
                fit_approx = fit_stretched_exponential(approx_times, approx_coherence)
                rec["approximations"].append({
                    "cluster_max_size": k,
                    "label": f"Cluster-{k}",
                    "times": approx_times.tolist(),
                    "coherence": approx_coherence.tolist(),
                    "fit": _jsonable(fit_approx),
                })
            # PyCCE
            try:
                from .pycce_adapter import run_pycce_coherence
                model_base = build_interacting_bath_model(
                    n_bath, r_min, r_max,
                    B_z=B_z, seed=bath_seed,
                    dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb,
                    cluster_max_size=1,
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                bath_config = model_base.base_model.bath_config
                n_points = model_base.n_steps + 1
                for order in gcce_orders:
                    pycce_result = run_pycce_coherence(
                        bath_config, B_z, order, sequence, t_max, n_points, freq_unit_hz,
                    )
                    pycce_times = np.array(pycce_result["times"], dtype=float)
                    pycce_coherence = np.array(pycce_result["coherence"], dtype=float)
                    fit_pycce = fit_stretched_exponential(pycce_times, pycce_coherence)
                    rec["pycce"] = {
                        "order": order,
                        "times": pycce_times.tolist(),
                        "coherence": pycce_coherence.tolist(),
                        "fit": _jsonable(fit_pycce),
                    }
            except ImportError:
                pass  # PyCCE not installed
            records.append(rec)
    return {
        "study": "pycce-benchmark",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "gcce_orders": gcce_orders,
        "sequence": sequence,
        "records": records,
    }


def run_secular_comparison_scan(
    *,
    n_bath: int,
    bath_seed: int,
    B_z_values: list[float],
    r_min: float = 5.0,
    r_max: float = 15.0,
    lambda_bb: float = 1.0,
    dt: float = 0.05,
    t_max: float = 5.0,
    n_cycles: int = 5,
    sequence: str = "ramsey",
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Run exact propagation with secular=True vs secular=False for each B_z."""
    from .interacting_bath_model import build_interacting_bath_model
    from .interacting_exact import propagate_exact_interacting_observables

    records = []
    for B_z in B_z_values:
        rec: dict[str, Any] = {"B_z": B_z, "secular": {}, "nonsecular": {}}
        for secular in [True, False]:
            model = build_interacting_bath_model(
                n_bath, r_min, r_max,
                B_z=B_z, seed=bath_seed,
                dt=dt, t_max=t_max,
                lambda_bb=lambda_bb,
                cluster_max_size=max(1, n_bath),
                sequence=sequence,
                freq_unit_hz=freq_unit_hz,
                secular_approximation=secular,
            )
            if n_bath <= exact_n_bath_max:
                ne_model = build_nonequilibrium_bath_model(
                    n_bath, r_min, r_max,
                    B_z=B_z, seed=bath_seed,
                    dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb,
                    cluster_max_size=max(1, n_bath),
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                    reset_protocol=ResetProtocol(reset_probability=1.0),
                    measurement_protocol=MeasurementProtocol(
                        mode="conditioned_projective", kept_outcome_label="ms0",
                    ),
                )
                # Override the interacting model with the one that has the correct secular setting
                ne_model = NonequilibriumBathModel(
                    interacting_model=model,
                    reset_protocol=ne_model.reset_protocol,
                    measurement_protocol=ne_model.measurement_protocol,
                    cycle_protocol=ne_model.cycle_protocol,
                    prepare_state=ne_model.prepare_state,
                    reset_target_state=ne_model.reset_target_state,
                    initial_factor_states=ne_model.initial_factor_states,
                    initial_bath_state=ne_model.initial_bath_state,
                    measurement_projector=ne_model.measurement_projector,
                    phase_flip_operator=ne_model.phase_flip_operator,
                )
                exact = run_exact_nonequilibrium_cycles(
                    ne_model, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
                )
                key = "secular" if secular else "nonsecular"
                rec[key] = {
                    "final_coherence": float(exact.pre_measurement_coherence[-1]),
                    "peak_negativity": float(np.max(exact.post_cycle_bath_entanglement_negativity)),
                    "coherence": exact.pre_measurement_coherence.tolist(),
                    "negativity": exact.post_cycle_bath_entanglement_negativity.tolist(),
                }
        records.append(rec)
    return {
        "study": "secular-comparison",
        "n_bath": n_bath,
        "bath_seed": bath_seed,
        "B_z_values": B_z_values,
        "records": records,
    }


def run_gcce_blind_spot_comparison(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    n_cycles: int = 12,
    r_min: float = 5.0,
    r_max: float = 15.0,
    B_z: float = 0.05,
    lambda_bb: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
    gcce_order: int = 2,
) -> dict[str, Any]:
    """Compare gCCE coherence (static) vs cycle-protocol bath observables (evolving)."""
    from .nonequilibrium_cycles import run_exact_nonequilibrium_cycles
    from .interacting_bath_model import build_interacting_bath_model

    records = []
    for n_bath in n_bath_values:
        for bath_seed in bath_seeds:
            model = build_nonequilibrium_bath_model(
                n_bath, r_min, r_max,
                seed=bath_seed, dt=dt, t_max=t_max,
                lambda_bb=lambda_bb, cluster_max_size=max(1, n_bath),
                sequence=sequence, freq_unit_hz=freq_unit_hz,
                B_z=B_z,
                reset_protocol=ResetProtocol(reset_probability=1.0),
                measurement_protocol=MeasurementProtocol(
                    mode="conditioned_projective", kept_outcome_label="ms0",
                ),
            )
            # Run exact cycles
            exact = None
            if n_bath <= exact_n_bath_max:
                exact = run_exact_nonequilibrium_cycles(
                    model, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
                )
            # Run gCCE (single-shot, same coherence for every cycle)
            pycce_result = None
            try:
                from .pycce_adapter import run_pycce_coherence
                model_base = build_interacting_bath_model(
                    n_bath, r_min, r_max,
                    B_z=B_z, seed=bath_seed,
                    dt=dt, t_max=t_max,
                    lambda_bb=lambda_bb,
                    cluster_max_size=1,
                    sequence=sequence,
                    freq_unit_hz=freq_unit_hz,
                )
                bath_config = model_base.base_model.bath_config
                n_points = model_base.n_steps + 1
                pycce_result = run_pycce_coherence(
                    bath_config, B_z, gcce_order, sequence, t_max, n_points, freq_unit_hz,
                )
            except ImportError:
                pass

            rec: dict[str, Any] = {
                "n_bath": n_bath,
                "bath_seed": bath_seed,
                "exact": _exact_record(exact) if exact is not None else None,
                "pycce": pycce_result,
                "descriptors": _summarize_nonequilibrium_descriptors(model),
            }
            records.append(rec)
    return {
        "study": "gcce-blind-spot",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "n_cycles": n_cycles,
        "gcce_order": gcce_order,
        "records": records,
    }


def run_measurement_conditioning_comparison(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    n_cycles: int = 12,
    r_min: float = 5.0,
    r_max: float = 15.0,
    B_z: float = 0.0,
    lambda_bb: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Compare conditioned, unconditional, and no-measurement cycle protocols."""
    from .nonequilibrium_cycles import (
        run_exact_nonequilibrium_cycles,
        run_exact_unconditional_cycles,
    )

    records = []
    for n_bath in n_bath_values:
        if n_bath > exact_n_bath_max:
            continue
        for bath_seed in bath_seeds:
            # Conditioned measurement
            model_cond = build_nonequilibrium_bath_model(
                n_bath, r_min, r_max,
                seed=bath_seed, dt=dt, t_max=t_max,
                lambda_bb=lambda_bb, cluster_max_size=max(1, n_bath),
                sequence=sequence, freq_unit_hz=freq_unit_hz,
                B_z=B_z,
                reset_protocol=ResetProtocol(reset_probability=1.0),
                measurement_protocol=MeasurementProtocol(
                    mode="conditioned_projective", kept_outcome_label="ms0",
                ),
            )
            conditioned = run_exact_nonequilibrium_cycles(
                model_cond, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
            )

            # Unconditional measurement
            unconditional = run_exact_unconditional_cycles(
                model_cond, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
            )

            records.append({
                "n_bath": n_bath,
                "bath_seed": bath_seed,
                "conditioned": _exact_record(conditioned),
                "unconditional": _exact_record(unconditional),
            })
    return {
        "study": "measurement-conditioning",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "n_cycles": n_cycles,
        "records": records,
    }


def run_bath_state_engineering_scan(
    *,
    n_bath_values: list[int],
    bath_seeds: list[int],
    n_cycles: int = 16,
    r_min: float = 5.0,
    r_max: float = 15.0,
    B_z: float = 0.0,
    lambda_bb: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    reset_probabilities: list[float] | None = None,
    sequences: list[str] | None = None,
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Run exact cycles with protocol variants to show bath state engineering."""
    from .nonequilibrium_cycles import run_exact_nonequilibrium_cycles

    reset_probabilities = reset_probabilities or [1.0, 0.25]
    sequences = sequences or ["ramsey", "hahn"]

    records = []
    for n_bath in n_bath_values:
        if n_bath > exact_n_bath_max:
            continue
        for bath_seed in bath_seeds:
            protocol_results = []
            for seq in sequences:
                for p_reset in reset_probabilities:
                    model = build_nonequilibrium_bath_model(
                        n_bath, r_min, r_max,
                        seed=bath_seed, dt=dt, t_max=t_max,
                        lambda_bb=lambda_bb, cluster_max_size=max(1, n_bath),
                        sequence=seq, freq_unit_hz=freq_unit_hz,
                        B_z=B_z,
                        reset_protocol=ResetProtocol(reset_probability=p_reset),
                        measurement_protocol=MeasurementProtocol(
                            mode="conditioned_projective", kept_outcome_label="ms0",
                        ),
                    )
                    exact = run_exact_nonequilibrium_cycles(
                        model, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
                    )
                    protocol_results.append({
                        "sequence": seq,
                        "reset_probability": p_reset,
                        "label": f"{seq}/p={p_reset}",
                        "exact": _exact_record(exact),
                    })
            records.append({
                "n_bath": n_bath,
                "bath_seed": bath_seed,
                "protocols": protocol_results,
            })
    return {
        "study": "bath-state-engineering",
        "n_bath_values": n_bath_values,
        "bath_seeds": bath_seeds,
        "n_cycles": n_cycles,
        "sequences": sequences,
        "reset_probabilities": reset_probabilities,
        "records": records,
    }


def run_bz_entanglement_crossover(
    *,
    n_bath: int = 3,
    bath_seeds: list[int],
    B_z_values: list[float],
    n_cycles: int = 12,
    r_min: float = 5.0,
    r_max: float = 15.0,
    lambda_bb: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    exact_n_bath_max: int = 4,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Sweep B_z values, run exact cycles, record negativity trajectories."""
    from .nonequilibrium_cycles import run_exact_nonequilibrium_cycles

    records = []
    for B_z in B_z_values:
        seed_records = []
        for bath_seed in bath_seeds:
            model = build_nonequilibrium_bath_model(
                n_bath, r_min, r_max,
                seed=bath_seed, dt=dt, t_max=t_max,
                lambda_bb=lambda_bb, cluster_max_size=max(1, n_bath),
                sequence=sequence, freq_unit_hz=freq_unit_hz,
                B_z=B_z,
                reset_protocol=ResetProtocol(reset_probability=1.0),
                measurement_protocol=MeasurementProtocol(
                    mode="conditioned_projective", kept_outcome_label="ms0",
                ),
            )
            exact = run_exact_nonequilibrium_cycles(
                model, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
            )
            seed_records.append({
                "bath_seed": bath_seed,
                "exact": _exact_record(exact),
                "descriptors": _summarize_nonequilibrium_descriptors(model),
            })
        negativities = [
            np.max(sr["exact"]["post_cycle_bath_entanglement_negativity"])
            for sr in seed_records
        ]
        records.append({
            "B_z": B_z,
            "seed_records": seed_records,
            "mean_peak_negativity": float(np.mean(negativities)),
            "std_peak_negativity": float(np.std(negativities)),
        })
    return {
        "study": "bz-entanglement-crossover",
        "n_bath": n_bath,
        "bath_seeds": bath_seeds,
        "B_z_values": B_z_values,
        "n_cycles": n_cycles,
        "records": records,
    }


def run_experimental_geometry_comparison(
    *,
    csv_path: str,
    random_seeds: list[int],
    n_cycles: int = 12,
    B_z: float = 0.0,
    lambda_bb: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 5.0,
    sequence: str = "ramsey",
    exact_n_bath_max: int = 6,
    freq_unit_hz: float = 1e5,
) -> dict[str, Any]:
    """Compare experimental geometry to random geometries at same n_bath."""
    from .experimental_geometry import load_experimental_bath
    from .nonequilibrium_cycles import run_exact_nonequilibrium_cycles

    exp_config = load_experimental_bath(csv_path, freq_unit_hz=freq_unit_hz)
    n_bath = exp_config.n_bath

    # Run experimental geometry
    model_exp = build_nonequilibrium_bath_model(
        n_bath, 0.0, 100.0,  # r_min/r_max unused when bath_config is provided
        seed=0, dt=dt, t_max=t_max,
        lambda_bb=lambda_bb, cluster_max_size=max(1, n_bath),
        sequence=sequence, freq_unit_hz=freq_unit_hz,
        B_z=B_z,
        reset_protocol=ResetProtocol(reset_probability=1.0),
        measurement_protocol=MeasurementProtocol(
            mode="conditioned_projective", kept_outcome_label="ms0",
        ),
        bath_config=exp_config,
    )
    exact_exp = run_exact_nonequilibrium_cycles(
        model_exp, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
    )
    exp_record = {
        "label": "experimental",
        "exact": _exact_record(exact_exp),
        "descriptors": _summarize_nonequilibrium_descriptors(model_exp),
    }

    # Run random geometries for comparison
    r_max = float(np.max(exp_config.distances)) * 1.2
    r_min = max(1.0, float(np.min(exp_config.distances)) * 0.8)
    random_records = []
    for seed in random_seeds:
        model_rand = build_nonequilibrium_bath_model(
            n_bath, r_min, r_max,
            seed=seed, dt=dt, t_max=t_max,
            lambda_bb=lambda_bb, cluster_max_size=max(1, n_bath),
            sequence=sequence, freq_unit_hz=freq_unit_hz,
            B_z=B_z,
            reset_protocol=ResetProtocol(reset_probability=1.0),
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0",
            ),
        )
        exact_rand = run_exact_nonequilibrium_cycles(
            model_rand, n_cycles=n_cycles, max_n_bath=exact_n_bath_max,
        )
        random_records.append({
            "label": f"random-seed-{seed}",
            "seed": seed,
            "exact": _exact_record(exact_rand),
            "descriptors": _summarize_nonequilibrium_descriptors(model_rand),
        })

    return {
        "study": "experimental-geometry",
        "csv_path": str(csv_path),
        "n_bath": n_bath,
        "n_cycles": n_cycles,
        "experimental": exp_record,
        "random_records": random_records,
    }


def save_nonequilibrium_experiment_json(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8")
