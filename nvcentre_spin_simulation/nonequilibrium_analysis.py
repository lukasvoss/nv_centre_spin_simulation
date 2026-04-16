"""Analysis helpers for the nonequilibrium NV + 13C bath platform."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr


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


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash ")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def compute_nonequilibrium_cycle_metrics(
    cycle_indices: np.ndarray,
    pre_measurement_coherence: np.ndarray,
    post_cycle_bath_polarization: np.ndarray,
    post_cycle_bath_entropy: np.ndarray,
    keep_probability: np.ndarray,
) -> dict[str, float]:
    coherence = np.asarray(pre_measurement_coherence, dtype=float)
    polarization = np.asarray(post_cycle_bath_polarization, dtype=float)
    entropy = np.asarray(post_cycle_bath_entropy, dtype=float)
    keep = np.asarray(keep_probability, dtype=float)
    if coherence.ndim != 1 or polarization.ndim != 1 or entropy.ndim != 1 or keep.ndim != 1:
        raise ValueError("Cycle metrics require one-dimensional histories.")
    if not (len(coherence) == len(polarization) == len(entropy) == len(keep) == len(cycle_indices)):
        raise ValueError("All nonequilibrium histories must have the same length.")

    coherence_diff = np.diff(coherence) if len(coherence) > 1 else np.array([], dtype=float)
    polarization_diff = np.diff(polarization) if len(polarization) > 1 else np.array([], dtype=float)
    span = float(np.max(polarization) - np.min(polarization)) if polarization.size else 0.0
    tolerance = max(1e-5, 0.05 * span)
    metastability_lifetime = float(cycle_indices[-1]) if cycle_indices.size else 0.0
    for index in range(len(polarization)):
        tail = polarization[index:]
        if tail.size and float(np.max(np.abs(tail - tail[-1]))) <= tolerance:
            metastability_lifetime = float(cycle_indices[index])
            break

    return {
        "final_coherence": float(coherence[-1]) if coherence.size else 0.0,
        "final_bath_polarization": float(polarization[-1]) if polarization.size else 0.0,
        "polarization_span": span,
        "entropy_span": float(np.max(entropy) - np.min(entropy)) if entropy.size else 0.0,
        "signal_drift": float(np.sum(np.abs(coherence_diff))) if coherence_diff.size else 0.0,
        "bath_state_change": float(np.sum(np.abs(polarization_diff))) if polarization_diff.size else 0.0,
        "nonstationarity_score": float(np.sum(np.abs(coherence_diff)) + np.sum(np.abs(polarization_diff))),
        "backflow_score": float(np.sum(np.clip(coherence_diff, 0.0, None))) if coherence_diff.size else 0.0,
        "metastability_lifetime": metastability_lifetime,
        "keep_probability_floor": float(np.min(keep)) if keep.size else 0.0,
        "mean_keep_probability": float(np.mean(keep)) if keep.size else 0.0,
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
        return {"threshold": None, "direction": None, "score": 0.0}
    thresholds = np.unique(np.quantile(x_train, np.linspace(0.15, 0.85, 15)))
    best = {"threshold": None, "direction": None, "score": -1.0}
    for direction in ("ge", "le"):
        for threshold in thresholds:
            prediction = (x_train >= threshold).astype(int) if direction == "ge" else (x_train <= threshold).astype(int)
            score = _balanced_accuracy(y_train, prediction)
            if score > best["score"]:
                best = {"threshold": float(threshold), "direction": direction, "score": float(score)}
    return best


def analyze_nonequilibrium_metastability_scan(scan: dict[str, Any]) -> dict[str, Any]:
    rows = []
    strongest_case = None
    reset_strength = []
    final_polarization = []
    for record in scan["records"]:
        # Prefer exact solver data for metastability metrics
        target = record.get("exact")
        if target is None:
            target = record["approximations"][0] if record["approximations"] else None
        if target is None:
            continue
        metric = float(target["metrics"]["polarization_span"])
        row = {
            "n_bath": record["n_bath"],
            "bath_seed": record["bath_seed"],
            "sequence": record["sequence"],
            "lambda_bb": record["lambda_bb"],
            "reset_probability": record["reset_probability"],
            "polarization_span": metric,
            "metastability_lifetime": float(target["metrics"]["metastability_lifetime"]),
            "final_bath_polarization": float(target["metrics"]["final_bath_polarization"]),
        }
        rows.append(row)
        reset_strength.append(float(record["reset_probability"]))
        final_polarization.append(float(target["metrics"]["final_bath_polarization"]))
        if strongest_case is None or metric > strongest_case["polarization_span"]:
            strongest_case = row

    if len(reset_strength) >= 3 and np.ptp(final_polarization) > 1e-12:
        correlation, pvalue = spearmanr(reset_strength, final_polarization)
        corr = float(correlation)
        pval = float(pvalue)
    else:
        corr = None
        pval = None

    return {
        "rows": rows,
        "strongest_case": strongest_case,
        "reset_vs_final_polarization_spearman": corr,
        "reset_vs_final_polarization_pvalue": pval,
        "n_records": len(rows),
    }


def analyze_nonequilibrium_benchmark(scan: dict[str, Any]) -> dict[str, Any]:
    exact_case_count = 0
    strongest_case = None
    solver_cluster_errors: dict[str, dict[int, list[float]]] = {}
    solver_cluster_polarization_errors: dict[str, dict[int, list[float]]] = {}
    refinement_counts: dict[str, dict[str, int]] = {}
    for record in scan["records"]:
        if record["exact"] is None:
            continue
        exact_case_count += 1
        approximations_by_solver: dict[str, dict[int, dict[str, Any]]] = {}
        for approximation in record["approximations"]:
            solver = str(approximation["solver"])
            cluster_max_size = int(approximation["cluster_max_size"])
            solver_cluster_errors.setdefault(solver, {}).setdefault(cluster_max_size, []).append(
                float(approximation["coherence_rmse_to_exact"])
            )
            solver_cluster_polarization_errors.setdefault(solver, {}).setdefault(cluster_max_size, []).append(
                float(approximation["bath_polarization_rmse_to_exact"])
            )
            approximations_by_solver.setdefault(solver, {})[cluster_max_size] = approximation
            if strongest_case is None or approximation["coherence_rmse_to_exact"] > strongest_case["coherence_rmse_to_exact"]:
                strongest_case = {
                    "sequence": record["sequence"],
                    "bath_seed": record["bath_seed"],
                    "lambda_bb": record.get("lambda_bb"),
                    "reset_probability": record.get("reset_probability"),
                    "cluster_max_size": approximation["cluster_max_size"],
                    "solver": approximation["solver"],
                    "coherence_rmse_to_exact": approximation["coherence_rmse_to_exact"],
                }
        for solver, by_cluster in approximations_by_solver.items():
            cluster_sizes = sorted(by_cluster)
            for left, right in zip(cluster_sizes[:-1], cluster_sizes[1:]):
                if by_cluster[right]["coherence_rmse_to_exact"] < by_cluster[left]["coherence_rmse_to_exact"]:
                    key = f"{right}_over_{left}"
                    refinement_counts.setdefault(solver, {})
                    refinement_counts[solver][key] = refinement_counts[solver].get(key, 0) + 1
    return {
        "exact_case_count": exact_case_count,
        "solver_cluster_median_coherence_rmse": {
            solver: {
                str(cluster_max_size): float(np.median(errors))
                for cluster_max_size, errors in sorted(by_cluster.items())
            }
            for solver, by_cluster in solver_cluster_errors.items()
        },
        "solver_cluster_median_polarization_rmse": {
            solver: {
                str(cluster_max_size): float(np.median(errors))
                for cluster_max_size, errors in sorted(by_cluster.items())
            }
            for solver, by_cluster in solver_cluster_polarization_errors.items()
        },
        "refinement_counts": refinement_counts,
        "cluster2_beats_cluster1_count": int(
            refinement_counts.get("jump", {}).get("2_over_1", 0)
            + refinement_counts.get("mean_field", {}).get("2_over_1", 0)
        ),
        "strongest_case": strongest_case,
    }


def analyze_nonequilibrium_inference_scan(scan: dict[str, Any]) -> dict[str, Any]:
    return scan["summary"]


def analyze_nonequilibrium_robustness_scan(scan: dict[str, Any]) -> dict[str, Any]:
    rows = []
    all_gates_pass_count = 0
    flagship_pass_count = 0
    benchmark_pass_count = 0
    inference_pass_count = 0
    strongest_slice = None
    weakest_slice = None
    for slice_result in scan["slice_results"]:
        metastability = analyze_nonequilibrium_metastability_scan(slice_result["metastability_scan"])
        benchmark = analyze_nonequilibrium_benchmark(slice_result["benchmark_scan"])
        inference = analyze_nonequilibrium_inference_scan(slice_result["inference_scan"])
        flagship_gate = (
            metastability["strongest_case"] is not None
            and metastability["strongest_case"]["polarization_span"] > 1e-4
        )
        benchmark_gate = benchmark["cluster2_beats_cluster1_count"] > 0
        inference_gate = inference["best_rule"]["test_balanced_accuracy"] >= 0.6
        all_gates = flagship_gate and benchmark_gate and inference_gate
        row = {
            "label": slice_result["label"],
            "r_min": float(slice_result["r_min"]),
            "r_max": float(slice_result["r_max"]),
            "flagship_gate_passed": flagship_gate,
            "benchmark_gate_passed": benchmark_gate,
            "inference_gate_passed": inference_gate,
            "all_gates_passed": all_gates,
            "strongest_polarization_span": (
                None if metastability["strongest_case"] is None else float(metastability["strongest_case"]["polarization_span"])
            ),
            "exact_case_count": int(benchmark["exact_case_count"]),
            "jump_cluster2_over_1_count": int(benchmark["refinement_counts"].get("jump", {}).get("2_over_1", 0)),
            "mean_field_cluster2_over_1_count": int(benchmark["refinement_counts"].get("mean_field", {}).get("2_over_1", 0)),
            "inference_test_balanced_accuracy": float(inference["best_rule"]["test_balanced_accuracy"]),
            "inference_best_feature": inference["best_rule"]["feature"],
        }
        rows.append(row)
        flagship_pass_count += int(flagship_gate)
        benchmark_pass_count += int(benchmark_gate)
        inference_pass_count += int(inference_gate)
        all_gates_pass_count += int(all_gates)
        if strongest_slice is None or (row["strongest_polarization_span"] or 0.0) > (strongest_slice["strongest_polarization_span"] or 0.0):
            strongest_slice = row
        weakness_key = (
            int(row["all_gates_passed"]),
            row["inference_test_balanced_accuracy"],
            row["strongest_polarization_span"] or 0.0,
        )
        if weakest_slice is None or weakness_key < (
            int(weakest_slice["all_gates_passed"]),
            weakest_slice["inference_test_balanced_accuracy"],
            weakest_slice["strongest_polarization_span"] or 0.0,
        ):
            weakest_slice = row

    n_slices = len(rows)
    robustness_pass_fraction = float(all_gates_pass_count / n_slices) if n_slices else 0.0
    robustness_gate_passed = robustness_pass_fraction >= 0.5
    return {
        "rows": rows,
        "n_slices": n_slices,
        "flagship_pass_count": flagship_pass_count,
        "benchmark_pass_count": benchmark_pass_count,
        "inference_pass_count": inference_pass_count,
        "all_gates_pass_count": all_gates_pass_count,
        "robustness_pass_fraction": robustness_pass_fraction,
        "robustness_gate_passed": robustness_gate_passed,
        "median_inference_test_balanced_accuracy": float(np.median([row["inference_test_balanced_accuracy"] for row in rows])) if rows else 0.0,
        "min_inference_test_balanced_accuracy": float(np.min([row["inference_test_balanced_accuracy"] for row in rows])) if rows else 0.0,
        "strongest_slice": strongest_slice,
        "weakest_slice": weakest_slice,
    }


def analyze_nonequilibrium_scaling_scan(scan: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[tuple[str, int, int], list[float]] = {}
    grouped_per_sample: dict[tuple[str, int, int], list[float]] = {}
    for row in scan["rows"]:
        key = (str(row["solver"]), int(row["n_bath"]), int(row["cluster_max_size"]))
        grouped.setdefault(key, []).append(float(row["elapsed_seconds"]))
        grouped_per_sample.setdefault(key, []).append(float(row["seconds_per_sample"]))
    summary_rows = []
    for (solver, n_bath, cluster_max_size), values in sorted(grouped.items()):
        per_sample = grouped_per_sample[(solver, n_bath, cluster_max_size)]
        summary_rows.append(
            {
                "solver": solver,
                "n_bath": n_bath,
                "cluster_max_size": cluster_max_size,
                "median_elapsed_seconds": float(np.median(values)),
                "median_seconds_per_sample": float(np.median(per_sample)),
                "max_elapsed_seconds": float(np.max(values)),
                "n_rows": len(values),
            }
        )
    return {
        "rows": summary_rows,
        "fastest_row": None if not summary_rows else min(summary_rows, key=lambda row: row["median_seconds_per_sample"]),
        "slowest_row": None if not summary_rows else max(summary_rows, key=lambda row: row["median_seconds_per_sample"]),
    }


def analyze_nonequilibrium_paper_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    core_robustness = analyze_nonequilibrium_robustness_scan(dataset["core_robustness_scan"])
    extension_rows = []
    for slice_result in dataset["extension_slice_results"]:
        metastability = analyze_nonequilibrium_metastability_scan(slice_result["metastability_scan"])
        benchmark = analyze_nonequilibrium_benchmark(slice_result["benchmark_scan"])
        inference = None
        if slice_result["inference_scan"] is not None:
            inference = analyze_nonequilibrium_inference_scan(slice_result["inference_scan"])
        extension_rows.append(
            {
                "label": slice_result["label"],
                "r_min": float(slice_result["r_min"]),
                "r_max": float(slice_result["r_max"]),
                "exact_anchor_enabled": bool(slice_result["exact_anchor_enabled"]),
                "strongest_polarization_span": (
                    None if metastability["strongest_case"] is None else float(metastability["strongest_case"]["polarization_span"])
                ),
                "exact_case_count": int(benchmark["exact_case_count"]),
                "jump_cluster2_over_1_count": int(benchmark["refinement_counts"].get("jump", {}).get("2_over_1", 0)),
                "mean_field_cluster2_over_1_count": int(benchmark["refinement_counts"].get("mean_field", {}).get("2_over_1", 0)),
                "inference_test_balanced_accuracy": (
                    None if inference is None else float(inference["best_rule"]["test_balanced_accuracy"])
                ),
            }
        )

    core_rows = core_robustness["rows"]
    span_threshold = 1e-2
    strong_span_count = sum(
        1
        for row in core_rows
        if row["strongest_polarization_span"] is not None and row["strongest_polarization_span"] > span_threshold
    )
    pass_fraction = core_robustness["robustness_pass_fraction"]
    min_inference_accuracy = core_robustness["min_inference_test_balanced_accuracy"]
    all_benchmark_pass = all(row["benchmark_gate_passed"] for row in core_rows)
    required_strong_span_count = int(np.ceil(0.75 * len(core_rows))) if core_rows else 0
    paper_gate_passed = (
        pass_fraction >= 0.75
        and min_inference_accuracy >= 0.70
        and all_benchmark_pass
        and strong_span_count >= required_strong_span_count
    )
    claim = (
        "In a localized dilute interacting 13C regime, repeated NV reset produces measurable nonequilibrium bath response, clustered Breuer propagation captures it with exact-anchor support, and early-cycle observables predict later-cycle response."
        if paper_gate_passed
        else "In a localized dilute interacting 13C regime, repeated NV reset produces promising nonequilibrium bath response, but the current robustness is still conditional rather than broad."
    )

    config = dataset["config"]
    parameter_rows = [
        {"parameter": "Core shell slices", "value": ", ".join(f"{row['label']} [{row['r_min']:.2f}, {row['r_max']:.2f}]" for row in core_rows)},
        {
            "parameter": "Extension shell slices",
            "value": ", ".join(
                f"{row['label']} [{row['r_min']:.2f}, {row['r_max']:.2f}]"
                for row in extension_rows
            ) or "none",
        },
        {"parameter": "Core bath sizes", "value": ", ".join(str(value) for value in config["core_n_bath_values"])},
        {"parameter": "Extension bath sizes", "value": ", ".join(str(value) for value in config["extension_n_bath_values"])},
        {"parameter": "Sequences", "value": ", ".join(config["sequences"])},
        {"parameter": "Lambda values", "value": ", ".join(f"{value:g}" for value in config["lambda_values"])},
        {"parameter": "Reset probabilities", "value": ", ".join(f"{value:g}" for value in config["reset_probabilities"])},
        {"parameter": "Benchmark reset probabilities", "value": ", ".join(f"{value:g}" for value in config["benchmark_reset_probabilities"])},
        {"parameter": "Cycle settings", "value": f"n_cycles={config['n_cycles']}, dt={config['dt']}, t_max={config['t_max']}"},
        {
            "parameter": "Sample counts",
            "value": (
                f"metastability={config['metastability_sample_count']}, "
                f"benchmark={config['benchmark_sample_count']}, "
                f"inference={config['inference_sample_count']}"
            ),
        },
    ]
    return {
        "core_robustness": core_robustness,
        "extension_rows": extension_rows,
        "parameter_rows": parameter_rows,
        "paper_gates": {
            "paper_gate_passed": paper_gate_passed,
            "pass_fraction": float(pass_fraction),
            "min_inference_balanced_accuracy": float(min_inference_accuracy),
            "all_core_benchmark_gates_passed": bool(all_benchmark_pass),
            "strong_span_count": int(strong_span_count),
            "required_strong_span_count": int(required_strong_span_count),
            "span_threshold": span_threshold,
            "recommended_claim": claim,
        },
    }


def build_nonequilibrium_report(
    metastability_scan: dict[str, Any],
    benchmark_scan: dict[str, Any],
    inference_scan: dict[str, Any],
    robustness_scan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metastability = analyze_nonequilibrium_metastability_scan(metastability_scan)
    benchmark = analyze_nonequilibrium_benchmark(benchmark_scan)
    inference = analyze_nonequilibrium_inference_scan(inference_scan)
    robustness = None if robustness_scan is None else analyze_nonequilibrium_robustness_scan(robustness_scan)
    flagship_gate = (
        metastability["strongest_case"] is not None
        and metastability["strongest_case"]["polarization_span"] > 1e-4
    )
    benchmark_gate = benchmark["cluster2_beats_cluster1_count"] > 0
    inference_gate = inference["best_rule"]["test_balanced_accuracy"] >= 0.6
    robustness_gate = True if robustness is None else robustness["robustness_gate_passed"]
    if flagship_gate and benchmark_gate and inference_gate and robustness_gate:
        claim = "nonequilibrium reset platform is strong enough for a metastability-facing paper path"
    elif flagship_gate and benchmark_gate and inference_gate:
        claim = "nonequilibrium platform is promising, but the saved positive result is still localized to a narrow shell regime"
    elif benchmark_gate:
        claim = "nonequilibrium platform is promising, but the current strongest paper path is still benchmark-first"
    else:
        claim = "nonequilibrium platform needs stronger exact-anchor support before paper-level claims"
    return {
        "title": "Nonequilibrium NV-13C reset platform report",
        "summary": {
            "metastability": metastability,
            "benchmark": benchmark,
            "inference": inference,
            "gates": {
                "flagship_gate_passed": flagship_gate,
                "benchmark_gate_passed": benchmark_gate,
                "inference_gate_passed": inference_gate,
                "robustness_gate_passed": robustness_gate,
                "recommended_claim": claim,
            },
        },
        "metastability": metastability,
        "benchmark": benchmark,
        "inference": inference,
        "robustness": robustness,
    }


def build_nonequilibrium_paper_report(
    dataset: dict[str, Any],
    scaling_scan: dict[str, Any],
) -> dict[str, Any]:
    dataset_summary = analyze_nonequilibrium_paper_dataset(dataset)
    scaling_summary = analyze_nonequilibrium_scaling_scan(scaling_scan)
    core_summary = dataset_summary["core_robustness"]
    strongest_slice = core_summary["strongest_slice"]
    return {
        "title": "Paper-first nonequilibrium NV-13C dataset report",
        "dataset": dataset_summary,
        "scaling": scaling_summary,
        "summary": {
            "main_slice_label": None if strongest_slice is None else strongest_slice["label"],
            "main_slice_inference_accuracy": (
                None if strongest_slice is None else float(strongest_slice["inference_test_balanced_accuracy"])
            ),
            "robustness_pass_fraction": float(core_summary["robustness_pass_fraction"]),
            "min_inference_balanced_accuracy": float(core_summary["min_inference_test_balanced_accuracy"]),
            "fastest_runtime_row": scaling_summary["fastest_row"],
            "slowest_runtime_row": scaling_summary["slowest_row"],
            "paper_gates": dataset_summary["paper_gates"],
        },
    }


def analyze_pulse_sequence_drift(scan: dict[str, Any]) -> dict[str, Any]:
    """Analyze sequence-dependent drift patterns from a pulse-sequence drift scan."""
    sequence_drift: dict[str, list[float]] = {}
    sequence_polarization_span: dict[str, list[float]] = {}
    for record in scan["records"]:
        for seq_result in record["sequence_results"]:
            seq = str(seq_result["sequence"])
            polarization = np.array(seq_result["post_cycle_bath_polarization_z"], dtype=float)
            drift = float(np.sum(np.abs(np.diff(polarization)))) if len(polarization) > 1 else 0.0
            span = float(np.max(polarization) - np.min(polarization)) if polarization.size else 0.0
            sequence_drift.setdefault(seq, []).append(drift)
            sequence_polarization_span.setdefault(seq, []).append(span)
    summary = {}
    for seq in scan["sequences"]:
        drifts = sequence_drift.get(seq, [])
        spans = sequence_polarization_span.get(seq, [])
        summary[seq] = {
            "median_drift": float(np.median(drifts)) if drifts else 0.0,
            "median_polarization_span": float(np.median(spans)) if spans else 0.0,
            "n_records": len(drifts),
        }
    return {
        "sequence_summary": summary,
        "sequences": scan["sequences"],
        "spectral_structure_detected": len(set(
            round(summary[seq]["median_polarization_span"], 4) for seq in scan["sequences"]
        )) > 1,
    }


def fit_stretched_exponential(
    times: np.ndarray,
    coherence: np.ndarray,
    *,
    bootstrap_ci: bool = False,
    n_bootstrap: int = 1000,
) -> dict[str, float]:
    """Fit coherence envelope to A*exp(-(t/T2)^n), returning T2, n, and fit quality.

    Normalizes by the initial amplitude so the fit works regardless of
    whether coherence starts at 1.0 or 0.5.

    When ``bootstrap_ci=True``, resamples the ``(t, coherence)`` data with
    replacement ``n_bootstrap`` times and reports 95% confidence intervals
    for T2 and n.
    """
    times = np.asarray(times, dtype=float)
    coherence = np.asarray(coherence, dtype=float)
    nan_result: dict[str, float] = {
        "T2": float("nan"), "n": float("nan"), "r_squared": 0.0,
        "T2_err": float("nan"), "n_err": float("nan"),
    }
    if coherence.size < 2:
        return nan_result
    # Normalize by initial amplitude
    amplitude = float(coherence[0]) if abs(coherence[0]) > 1e-30 else 1.0
    coherence_norm = coherence / amplitude
    mask = (times > 0) & np.isfinite(coherence_norm) & (coherence_norm > 1e-6)
    t_fit = times[mask]
    c_fit = coherence_norm[mask]
    if t_fit.size < 3:
        return nan_result

    def model(t: np.ndarray, t2: float, n: float) -> np.ndarray:
        return np.exp(-np.power(t / t2, n))

    try:
        popt, pcov = curve_fit(
            model, t_fit, c_fit,
            p0=[float(t_fit[-1]) * 0.5, 2.0],
            bounds=([1e-10, 0.1], [100.0 * float(t_fit[-1]), 10.0]),
            maxfev=5000,
        )
        t2_fit, n_fit = float(popt[0]), float(popt[1])
        perr = np.sqrt(np.diag(pcov))
        t2_err, n_err = float(perr[0]), float(perr[1])
        residuals = c_fit - model(t_fit, t2_fit, n_fit)
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((c_fit - np.mean(c_fit)) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 0.0
    except (RuntimeError, ValueError):
        t2_fit, n_fit, r_squared = float("nan"), float("nan"), 0.0
        t2_err, n_err = float("nan"), float("nan")

    result: dict[str, float] = {
        "T2": t2_fit, "n": n_fit, "r_squared": r_squared,
        "T2_err": t2_err, "n_err": n_err,
    }

    if bootstrap_ci and np.isfinite(t2_fit):
        rng = np.random.default_rng(0)
        t2_samples = []
        n_samples = []
        for _ in range(n_bootstrap):
            indices = rng.choice(len(t_fit), size=len(t_fit), replace=True)
            t_boot = t_fit[indices]
            c_boot = c_fit[indices]
            order = np.argsort(t_boot)
            t_boot, c_boot = t_boot[order], c_boot[order]
            try:
                bp, _ = curve_fit(
                    model, t_boot, c_boot,
                    p0=[t2_fit, n_fit],
                    bounds=([1e-10, 0.1], [100.0 * float(t_fit[-1]), 10.0]),
                    maxfev=5000,
                )
                t2_samples.append(float(bp[0]))
                n_samples.append(float(bp[1]))
            except (RuntimeError, ValueError):
                continue
        if len(t2_samples) >= 10:
            t2_arr = np.array(t2_samples)
            n_arr = np.array(n_samples)
            result["T2_ci_lo"] = float(np.percentile(t2_arr, 2.5))
            result["T2_ci_hi"] = float(np.percentile(t2_arr, 97.5))
            result["n_ci_lo"] = float(np.percentile(n_arr, 2.5))
            result["n_ci_hi"] = float(np.percentile(n_arr, 97.5))

    return result


def analyze_disorder_averaged_coherence(scan: dict[str, Any]) -> dict[str, Any]:
    """Disorder-average coherence traces and fit stretched exponential exponents.

    In addition to fitting the mean trace, also fits each individual seed
    trace and reports seed-level variability (``T2_seed_mean``,
    ``T2_seed_std``, ``n_seed_mean``, ``n_seed_std``).
    """
    results_by_key: dict[tuple[int, float, str, int], list[np.ndarray]] = {}
    times_by_key: dict[tuple[int, float, str, int], np.ndarray] = {}
    for record in scan["records"]:
        n_bath = int(record["n_bath"])
        lambda_bb = float(record["lambda_bb"])
        if record["exact"] is not None:
            key = (n_bath, lambda_bb, "exact", 0)
            results_by_key.setdefault(key, []).append(
                np.array(record["exact"]["coherence"], dtype=float)
            )
            times_by_key[key] = np.array(record["exact"]["times"], dtype=float)
        for approx in record["approximations"]:
            key = (n_bath, lambda_bb, "cluster", int(approx["cluster_max_size"]))
            results_by_key.setdefault(key, []).append(
                np.array(approx["coherence"], dtype=float)
            )
            times_by_key[key] = np.array(approx["times"], dtype=float)
    fit_rows = []
    for key, traces in results_by_key.items():
        n_bath, lambda_bb, solver_type, cluster_size = key
        stacked = np.stack(traces, axis=0)
        mean_coherence = np.mean(stacked, axis=0)
        times = times_by_key[key]
        fit = fit_stretched_exponential(times, mean_coherence)

        # Per-seed fits for disorder variability
        seed_t2s = []
        seed_ns = []
        for trace in traces:
            seed_fit = fit_stretched_exponential(times, trace)
            if np.isfinite(seed_fit["T2"]):
                seed_t2s.append(seed_fit["T2"])
            if np.isfinite(seed_fit["n"]):
                seed_ns.append(seed_fit["n"])

        fit_rows.append({
            "n_bath": n_bath,
            "lambda_bb": lambda_bb,
            "solver_type": solver_type,
            "cluster_max_size": cluster_size,
            "n_seeds": len(traces),
            "T2": fit["T2"],
            "n_exponent": fit["n"],
            "r_squared": fit["r_squared"],
            "T2_err": fit["T2_err"],
            "n_err": fit["n_err"],
            "T2_seed_mean": float(np.mean(seed_t2s)) if seed_t2s else float("nan"),
            "T2_seed_std": float(np.std(seed_t2s)) if len(seed_t2s) > 1 else float("nan"),
            "n_seed_mean": float(np.mean(seed_ns)) if seed_ns else float("nan"),
            "n_seed_std": float(np.std(seed_ns)) if len(seed_ns) > 1 else float("nan"),
        })
    return {
        "fit_rows": fit_rows,
        "n_bath_values": scan["n_bath_values"],
        "lambda_values": scan["lambda_values"],
    }


def _configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_", dir="/tmp")
    if "XDG_CACHE_HOME" not in os.environ:
        os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="xdgcache_", dir="/tmp")
    import matplotlib

    matplotlib.use("Agg")


def save_nonequilibrium_metastability_plot(scan: dict[str, Any], path: Path) -> None:
    """Plot reset-driven bath polarization vs cycle.

    Prefers exact solver data when available; falls back to approximate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    grouped: dict[float, list[np.ndarray]] = {}
    for record in scan["records"]:
        # Prefer exact solver data for polarization traces
        exact = record.get("exact")
        if exact is not None and "post_cycle_bath_polarization_z" in exact:
            grouped.setdefault(float(record["reset_probability"]), []).append(
                np.array(exact["post_cycle_bath_polarization_z"], dtype=float)
            )
        else:
            approximation = next(
                (item for item in record["approximations"] if item["solver"] == "jump" and item["cluster_max_size"] == 2),
                record["approximations"][0],
            )
            grouped.setdefault(float(record["reset_probability"]), []).append(
                np.array(approximation["post_cycle_bath_polarization_z"], dtype=float)
            )

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    for reset_probability, histories in sorted(grouped.items()):
        stacked = np.stack(histories, axis=0)
        median = np.median(stacked, axis=0)
        q25 = np.percentile(stacked, 25, axis=0)
        q75 = np.percentile(stacked, 75, axis=0)
        cycles = np.arange(1, stacked.shape[1] + 1)
        line, = axis.plot(
            cycles, median,
            marker="o", linewidth=1.5,
            label=f"reset={reset_probability:.2f}",
        )
        axis.fill_between(cycles, q25, q75, alpha=0.15, color=line.get_color())
    axis.set_xlabel("Cycle")
    axis.set_ylabel("Bath polarization")
    axis.set_title("Reset-driven bath polarization (exact)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_nonequilibrium_phase_plot(scan: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    rows = scan["rows"]
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    scatter = axis.scatter(
        [row["reset_probability"] for row in rows],
        [row["lambda_bb"] for row in rows],
        c=[row["final_bath_polarization"] for row in rows],
        cmap="viridis",
        edgecolor="black",
        linewidth=0.4,
    )
    axis.set_xlabel("Reset probability")
    axis.set_ylabel(r"$\lambda_{\mathrm{bb}}$")
    axis.set_title("Reset-rate phase map")
    figure.colorbar(scatter, ax=axis, label="Final bath polarization")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_nonequilibrium_benchmark_plot(scan: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    labels = []
    values = []
    style_labels = {"jump": "J", "mean_field": "MF"}
    solver_order = {"jump": 0, "mean_field": 1}
    combinations = sorted(
        {
            (str(approximation["solver"]), int(approximation["cluster_max_size"]))
            for record in scan["records"]
            if record["exact"] is not None
            for approximation in record["approximations"]
        },
        key=lambda item: (solver_order.get(item[0], 99), item[1]),
    )
    for solver, cluster_max_size in combinations:
        errors = [
            float(approximation["coherence_rmse_to_exact"])
            for record in scan["records"]
            if record["exact"] is not None
            for approximation in record["approximations"]
            if approximation["solver"] == solver and int(approximation["cluster_max_size"]) == cluster_max_size
        ]
        labels.append(f"{style_labels.get(solver, solver[:2].upper())}{cluster_max_size}")
        values.append(float(np.median(errors)) if errors else np.nan)

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    colors = ["#475569", "#0f766e", "#1d4ed8", "#a16207", "#9a3412", "#7c2d12"]
    axis.bar(labels, values, color=colors[: len(labels)])
    axis.set_ylabel("Median coherence RMSE to exact")
    axis.set_title("Nonequilibrium benchmark")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_nonequilibrium_robustness_plot(scan: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    summary = analyze_nonequilibrium_robustness_scan(scan)
    rows = summary["rows"]
    labels = [row["label"] for row in rows]
    accuracies = [row["inference_test_balanced_accuracy"] for row in rows]
    spans = [0.0 if row["strongest_polarization_span"] is None else row["strongest_polarization_span"] for row in rows]
    colors = ["#0f766e" if row["all_gates_passed"] else "#b45309" for row in rows]

    figure, axis_left = plt.subplots(figsize=(7.0, 4.8))
    x = np.arange(len(rows))
    axis_left.bar(x, accuracies, color=colors, alpha=0.85)
    axis_left.axhline(0.6, color="#64748b", linestyle="--", linewidth=1.0)
    axis_left.set_ylabel("Held-out balanced accuracy")
    axis_left.set_ylim(0.0, 1.0)
    axis_left.set_xticks(x, labels, rotation=20, ha="right")

    axis_right = axis_left.twinx()
    axis_right.plot(x, spans, color="#1d4ed8", marker="o", linewidth=1.5)
    axis_right.set_ylabel("Strongest polarization span")
    axis_left.set_title("Nonequilibrium robustness across shell slices")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_nonequilibrium_inference_plot(scan: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    summary = analyze_nonequilibrium_inference_scan(scan)
    best_rule = summary["best_rule"]
    feature = best_rule["feature"]
    if feature is None:
        raise ValueError("Inference plot requires a fitted best-rule feature.")
    train_rows = [row for row in scan["records"] if row["split"] == "train"]
    test_rows = [row for row in scan["records"] if row["split"] == "test"]

    figure, axis = plt.subplots(figsize=(6.8, 4.8))
    axis.scatter(
        [row["early_metrics"][feature] for row in train_rows],
        [row["label_score"] for row in train_rows],
        color="#0f766e",
        alpha=0.75,
        label="train",
    )
    axis.scatter(
        [row["early_metrics"][feature] for row in test_rows],
        [row["label_score"] for row in test_rows],
        color="#1d4ed8",
        alpha=0.75,
        marker="s",
        label="test",
    )
    axis.axvline(float(best_rule["threshold"]), color="#b45309", linestyle="--", linewidth=1.2)
    axis.axhline(float(summary["label_threshold"]), color="#64748b", linestyle=":", linewidth=1.2)
    axis.set_xlabel(f"Early-cycle {feature}")
    axis.set_ylabel("Later-cycle response score")
    axis.set_title("Early-to-late nonequilibrium response rule")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_nonequilibrium_scaling_plot(scan: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    summary = analyze_nonequilibrium_scaling_scan(scan)
    figure, axis = plt.subplots(figsize=(7.0, 4.8))
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in summary["rows"]:
        key = (str(row["solver"]), int(row["cluster_max_size"]))
        grouped.setdefault(key, []).append(row)
    colors = {
        ("jump", 1): "#475569",
        ("jump", 2): "#0f766e",
        ("jump", 3): "#1d4ed8",
        ("mean_field", 1): "#a16207",
        ("mean_field", 2): "#c2410c",
        ("mean_field", 3): "#7c2d12",
    }
    for (solver, cluster_max_size), rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda row: row["n_bath"])
        axis.plot(
            [row["n_bath"] for row in ordered],
            [row["median_seconds_per_sample"] for row in ordered],
            marker="o",
            linewidth=1.6,
            color=colors.get((solver, cluster_max_size)),
            label=f"{solver} c={cluster_max_size}",
        )
    axis.set_xlabel(r"$N_{\mathrm{bath}}$")
    axis.set_ylabel("Median seconds per sample")
    axis.set_title("Nonequilibrium runtime scaling")
    axis.legend(ncols=2, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_sequence_drift_plot(scan: dict[str, Any], path: Path) -> None:
    """Plot bath polarization drift as function of cycle, colored by pulse sequence.

    Prefers exact solver data when available; falls back to approximate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    colors = ["#475569", "#0f766e", "#1d4ed8", "#a16207", "#9a3412"]

    # Collect exact and approximate traces separately
    exact_pol: dict[str, list[np.ndarray]] = {}
    exact_ent: dict[str, list[np.ndarray]] = {}
    approx_pol: dict[str, list[np.ndarray]] = {}
    for record in scan["records"]:
        for seq_result in record["sequence_results"]:
            seq = str(seq_result["sequence"])
            if seq_result.get("exact_post_cycle_bath_polarization_z") is not None:
                exact_pol.setdefault(seq, []).append(
                    np.array(seq_result["exact_post_cycle_bath_polarization_z"], dtype=float)
                )
            if seq_result.get("exact_post_cycle_bath_entanglement_negativity") is not None:
                exact_ent.setdefault(seq, []).append(
                    np.array(seq_result["exact_post_cycle_bath_entanglement_negativity"], dtype=float)
                )
            approx_pol.setdefault(seq, []).append(
                np.array(seq_result["post_cycle_bath_polarization_z"], dtype=float)
            )

    # Left panel: polarization drift (exact if available, else approximate)
    source_pol = exact_pol if exact_pol else approx_pol
    source_label = "exact" if exact_pol else "approx"
    for ci, (seq, traces) in enumerate(sorted(source_pol.items())):
        stacked = np.stack(traces, axis=0)
        median = np.median(stacked, axis=0)
        q25 = np.percentile(stacked, 25, axis=0)
        q75 = np.percentile(stacked, 75, axis=0)
        cycles = np.arange(1, len(median) + 1)
        c = colors[ci % len(colors)]
        axes[0].plot(cycles, median, marker="o", linewidth=1.5, color=c, label=seq)
        axes[0].fill_between(cycles, q25, q75, alpha=0.15, color=c)
    axes[0].set_xlabel("Cycle")
    axes[0].set_ylabel("Bath polarization")
    axes[0].set_title(f"Polarization drift ({source_label})")
    axes[0].legend(fontsize=8)

    # Right panel: entanglement negativity (exact only)
    if exact_ent:
        for ci, (seq, traces) in enumerate(sorted(exact_ent.items())):
            stacked = np.stack(traces, axis=0)
            median = np.median(stacked, axis=0)
            q25 = np.percentile(stacked, 25, axis=0)
            q75 = np.percentile(stacked, 75, axis=0)
            cycles = np.arange(1, len(median) + 1)
            c = colors[ci % len(colors)]
            axes[1].plot(cycles, median, marker="o", linewidth=1.5, color=c, label=seq)
            axes[1].fill_between(cycles, q25, q75, alpha=0.15, color=c)
        axes[1].set_xlabel("Cycle")
        axes[1].set_ylabel("Bath entanglement negativity")
        axes[1].set_title("Entanglement growth (exact)")
        axes[1].legend(fontsize=8)
    else:
        axes[1].set_visible(False)

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_entanglement_vs_cycle_plot(scan: dict[str, Any], path: Path) -> None:
    """Plot bath entanglement negativity vs cycle from a metastability scan.

    Prefers exact solver data (which captures genuine entanglement) over
    approximate solver data (cluster-1 produces zero by construction).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    # Group by reset probability, preferring exact solver data
    grouped: dict[float, list[np.ndarray]] = {}
    for record in scan["records"]:
        reset_prob = float(record["reset_probability"])
        # Prefer exact solver data — it captures real entanglement
        exact = record.get("exact")
        if exact is not None and "post_cycle_bath_entanglement_negativity" in exact:
            grouped.setdefault(reset_prob, []).append(
                np.array(exact["post_cycle_bath_entanglement_negativity"], dtype=float)
            )
            continue
        # Fall back to approximations only if no exact data
        for approx in record.get("approximations", []):
            if "post_cycle_bath_entanglement_negativity" in approx:
                grouped.setdefault(reset_prob, []).append(
                    np.array(approx["post_cycle_bath_entanglement_negativity"], dtype=float)
                )
                break
    if not grouped:
        axis.text(0.5, 0.5, "No entanglement data available",
                  ha="center", va="center", transform=axis.transAxes)
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        return
    for reset_prob, traces in sorted(grouped.items()):
        stacked = np.stack(traces, axis=0)
        median = np.median(stacked, axis=0)
        q25 = np.percentile(stacked, 25, axis=0)
        q75 = np.percentile(stacked, 75, axis=0)
        cycles = np.arange(1, len(median) + 1)
        line, = axis.plot(
            cycles, median,
            marker="o", linewidth=1.5,
            label=f"reset={reset_prob:.2f}",
        )
        axis.fill_between(cycles, q25, q75, alpha=0.15, color=line.get_color())
    axis.set_xlabel("Cycle")
    axis.set_ylabel("Mean pairwise negativity")
    axis.set_title("Bath entanglement vs reset cycles (exact solver)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_disorder_coherence_exponent_plot(analysis: dict[str, Any], path: Path) -> None:
    """Plot fitted stretched-exponential exponents vs lambda_bb."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in analysis["fit_rows"]:
        label = f"{row['solver_type']}" if row["solver_type"] == "exact" else f"cluster-{row['cluster_max_size']}"
        grouped.setdefault(label, []).append(row)
    colors = {"exact": "#0f766e", "cluster-1": "#475569", "cluster-2": "#1d4ed8", "cluster-3": "#a16207"}
    for label, rows in sorted(grouped.items()):
        rows_sorted = sorted(rows, key=lambda r: r["lambda_bb"])
        lambdas = [r["lambda_bb"] for r in rows_sorted]
        exponents = [r["n_exponent"] for r in rows_sorted]
        yerr = [r.get("n_seed_std", 0.0) or 0.0 for r in rows_sorted]
        has_err = any(e > 0 for e in yerr)
        if has_err:
            axis.errorbar(
                lambdas, exponents, yerr=yerr,
                marker="o", linewidth=1.5, capsize=3,
                color=colors.get(label, "#64748b"),
                label=label,
            )
        else:
            axis.plot(
                lambdas, exponents,
                marker="o", linewidth=1.5,
                color=colors.get(label, "#64748b"),
                label=label,
            )
    axis.axhline(3.0, color="#b45309", linestyle="--", linewidth=1.0, label="n=3 (dilute 3D)")
    axis.set_xlabel(r"$\lambda_{\mathrm{bb}}$")
    axis.set_ylabel("Stretched-exponential exponent n")
    axis.set_title("Disorder-averaged coherence decay exponent")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_bath_size_scaling_plot(
    metastability_scan: dict[str, Any],
    coherence_analysis: dict[str, Any],
    path: Path,
) -> None:
    """2x2 panel: (a) polarization span vs N, (b) peak entanglement vs N,
    (c) stretched-exp exponent n vs N, (d) cluster-1 vs cluster-2 coherence divergence vs N."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.5))

    # (a) Polarization span vs N_bath from metastability scan
    nbath_spans: dict[int, list[float]] = {}
    nbath_entanglement: dict[int, list[float]] = {}
    for record in metastability_scan["records"]:
        n_bath = int(record["n_bath"])
        target = record.get("exact")
        if target is None:
            # Fall back to best approximation
            target = next(
                (a for a in record.get("approximations", []) if a["solver"] == "jump" and a["cluster_max_size"] == 2),
                record["approximations"][0] if record.get("approximations") else None,
            )
        if target is None:
            continue
        span = float(target["metrics"]["polarization_span"])
        nbath_spans.setdefault(n_bath, []).append(span)
        # Bath entanglement
        ent = target.get("post_cycle_bath_entanglement_negativity")
        if ent is not None:
            peak = float(np.max(ent))
            nbath_entanglement.setdefault(n_bath, []).append(peak)

    if nbath_spans:
        n_baths_sorted = sorted(nbath_spans.keys())
        medians = [float(np.median(nbath_spans[n])) for n in n_baths_sorted]
        q25 = [float(np.percentile(nbath_spans[n], 25)) for n in n_baths_sorted]
        q75 = [float(np.percentile(nbath_spans[n], 75)) for n in n_baths_sorted]
        axes[0, 0].plot(n_baths_sorted, medians, "o-", color="#0f766e", linewidth=1.5)
        axes[0, 0].fill_between(n_baths_sorted, q25, q75, alpha=0.15, color="#0f766e")
    axes[0, 0].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[0, 0].set_ylabel("Polarization span")
    axes[0, 0].set_title("(a) Polarization span vs bath size")

    # (b) Peak entanglement vs N_bath
    if nbath_entanglement:
        n_baths_sorted = sorted(nbath_entanglement.keys())
        medians = [float(np.median(nbath_entanglement[n])) for n in n_baths_sorted]
        q25 = [float(np.percentile(nbath_entanglement[n], 25)) for n in n_baths_sorted]
        q75 = [float(np.percentile(nbath_entanglement[n], 75)) for n in n_baths_sorted]
        axes[0, 1].plot(n_baths_sorted, medians, "o-", color="#1d4ed8", linewidth=1.5)
        axes[0, 1].fill_between(n_baths_sorted, q25, q75, alpha=0.15, color="#1d4ed8")
    axes[0, 1].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[0, 1].set_ylabel("Peak bath entanglement negativity")
    axes[0, 1].set_title("(b) Peak entanglement vs bath size")

    # (c) Stretched-exp exponent n vs N_bath from coherence analysis
    exact_rows = [r for r in coherence_analysis["fit_rows"] if r["solver_type"] == "exact"]
    cluster_rows = [r for r in coherence_analysis["fit_rows"] if r["solver_type"] == "cluster"]
    for rows, label, color in [(exact_rows, "exact", "#0f766e"), (cluster_rows, "cluster", "#475569")]:
        nbath_exp: dict[int, list[float]] = {}
        for r in rows:
            if np.isfinite(r["n_exponent"]):
                nbath_exp.setdefault(r["n_bath"], []).append(r["n_exponent"])
        if nbath_exp:
            ns = sorted(nbath_exp.keys())
            means = [float(np.mean(nbath_exp[n])) for n in ns]
            axes[1, 0].plot(ns, means, "o-", color=color, linewidth=1.5, label=label)
    axes[1, 0].axhline(3.0, color="#b45309", linestyle="--", linewidth=1.0, label="n=3 (dilute 3D)")
    axes[1, 0].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[1, 0].set_ylabel("Stretched-exp exponent n")
    axes[1, 0].set_title("(c) Decoherence exponent vs bath size")
    axes[1, 0].legend(fontsize=7)

    # (d) Cluster-1 vs cluster-2 coherence divergence vs N_bath
    c1_t2: dict[int, list[float]] = {}
    c2_t2: dict[int, list[float]] = {}
    for r in coherence_analysis["fit_rows"]:
        if r["solver_type"] != "cluster" or not np.isfinite(r["T2"]) or r["T2"] <= 0:
            continue
        if r["cluster_max_size"] == 1:
            c1_t2.setdefault(r["n_bath"], []).append(r["T2"])
        elif r["cluster_max_size"] == 2:
            c2_t2.setdefault(r["n_bath"], []).append(r["T2"])
    common_ns = sorted(set(c1_t2.keys()) & set(c2_t2.keys()))
    if common_ns:
        ratios = [float(np.mean(c2_t2[n]) / np.mean(c1_t2[n])) for n in common_ns]
        axes[1, 1].plot(common_ns, ratios, "o-", color="#a16207", linewidth=1.5)
        axes[1, 1].axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0)
    axes[1, 1].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[1, 1].set_ylabel(r"$T_2^{(\mathrm{cluster-2})} / T_2^{(\mathrm{cluster-1})}$")
    axes[1, 1].set_title("(d) Solver differentiation vs bath size")

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_solver_differentiation_plot(coherence_analysis: dict[str, Any], path: Path) -> None:
    """Plot |coherence_cluster1 - coherence_cluster2| averaged over seeds vs N_bath."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))

    # T2 ratio: cluster-2 / cluster-1 vs N_bath
    c1_t2: dict[int, list[float]] = {}
    c2_t2: dict[int, list[float]] = {}
    for r in coherence_analysis["fit_rows"]:
        if r["solver_type"] != "cluster" or not np.isfinite(r["T2"]) or r["T2"] <= 0:
            continue
        if r["cluster_max_size"] == 1:
            c1_t2.setdefault(r["n_bath"], []).append(r["T2"])
        elif r["cluster_max_size"] == 2:
            c2_t2.setdefault(r["n_bath"], []).append(r["T2"])
    common_ns = sorted(set(c1_t2.keys()) & set(c2_t2.keys()))
    if common_ns:
        ratios = [float(np.mean(c2_t2[n]) / np.mean(c1_t2[n])) for n in common_ns]
        axes[0].plot(common_ns, ratios, "o-", color="#0f766e", linewidth=1.8)
        axes[0].axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[0].set_ylabel(r"$T_2$ ratio (cluster-2 / cluster-1)")
    axes[0].set_title("Coherence time ratio")

    # Exponent difference: cluster-2 vs cluster-1
    c1_exp: dict[int, list[float]] = {}
    c2_exp: dict[int, list[float]] = {}
    for r in coherence_analysis["fit_rows"]:
        if r["solver_type"] != "cluster" or not np.isfinite(r["n_exponent"]):
            continue
        if r["cluster_max_size"] == 1:
            c1_exp.setdefault(r["n_bath"], []).append(r["n_exponent"])
        elif r["cluster_max_size"] == 2:
            c2_exp.setdefault(r["n_bath"], []).append(r["n_exponent"])
    common_ns_exp = sorted(set(c1_exp.keys()) & set(c2_exp.keys()))
    if common_ns_exp:
        diffs = [abs(float(np.mean(c2_exp[n]) - np.mean(c1_exp[n]))) for n in common_ns_exp]
        axes[1].plot(common_ns_exp, diffs, "o-", color="#1d4ed8", linewidth=1.8)
    axes[1].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[1].set_ylabel(r"$|\Delta n|$ (cluster-2 vs cluster-1)")
    axes[1].set_title("Exponent difference")

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_lambda_sensitivity_vs_bath_size_plot(coherence_analysis: dict[str, Any], path: Path) -> None:
    """Plot exponent n vs lambda_bb, one line per N_bath — showing whether lambda_bb matters at larger N."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.0, 5.0))

    # Group exact fit rows by n_bath
    exact_rows = [r for r in coherence_analysis["fit_rows"] if r["solver_type"] == "exact"]
    nbath_set = sorted(set(r["n_bath"] for r in exact_rows))
    colors_list = ["#0f766e", "#1d4ed8", "#a16207", "#9a3412", "#475569", "#7c2d12"]

    for ci, n_bath in enumerate(nbath_set):
        rows = sorted(
            [r for r in exact_rows if r["n_bath"] == n_bath],
            key=lambda r: r["lambda_bb"],
        )
        if not rows:
            continue
        lambdas = [r["lambda_bb"] for r in rows]
        exponents = [r["n_exponent"] for r in rows]
        yerr = [r.get("n_seed_std", 0.0) or 0.0 for r in rows]
        c = colors_list[ci % len(colors_list)]
        if any(e > 0 for e in yerr):
            axis.errorbar(lambdas, exponents, yerr=yerr, fmt="o-", color=c,
                          linewidth=1.5, capsize=3, label=f"N={n_bath}")
        else:
            axis.plot(lambdas, exponents, "o-", color=c, linewidth=1.5, label=f"N={n_bath}")

    # If no exact data, fall back to cluster data
    if not exact_rows:
        cluster_rows = [r for r in coherence_analysis["fit_rows"] if r["solver_type"] == "cluster" and r["cluster_max_size"] == 2]
        nbath_set = sorted(set(r["n_bath"] for r in cluster_rows))
        for ci, n_bath in enumerate(nbath_set):
            rows = sorted(
                [r for r in cluster_rows if r["n_bath"] == n_bath],
                key=lambda r: r["lambda_bb"],
            )
            if not rows:
                continue
            lambdas = [r["lambda_bb"] for r in rows]
            exponents = [r["n_exponent"] for r in rows]
            yerr = [r.get("n_seed_std", 0.0) or 0.0 for r in rows]
            c = colors_list[ci % len(colors_list)]
            if any(e > 0 for e in yerr):
                axis.errorbar(lambdas, exponents, yerr=yerr, fmt="o--", color=c,
                              linewidth=1.5, capsize=3, label=f"N={n_bath} (cluster-2)")
            else:
                axis.plot(lambdas, exponents, "o--", color=c, linewidth=1.5, label=f"N={n_bath} (cluster-2)")

    axis.axhline(3.0, color="#b45309", linestyle="--", linewidth=1.0, label="n=3 (dilute 3D)")
    axis.set_xlabel(r"$\lambda_{\mathrm{bb}}$")
    axis.set_ylabel("Stretched-exponential exponent n")
    axis.set_title(r"$\lambda_{\mathrm{bb}}$ sensitivity by bath size")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_nv_bath_entanglement_plot(scan: dict[str, Any], path: Path) -> None:
    """Plot NV-bath linear entropy vs cycle from a metastability scan, grouped by reset probability.

    Only uses exact solver data (the NV-bath entropy requires the full joint state).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    grouped: dict[float, list[np.ndarray]] = {}
    for record in scan["records"]:
        reset_prob = float(record["reset_probability"])
        exact = record.get("exact")
        if exact is not None and exact.get("nv_bath_linear_entropy") is not None:
            grouped.setdefault(reset_prob, []).append(
                np.array(exact["nv_bath_linear_entropy"], dtype=float)
            )
    if not grouped:
        axis.text(0.5, 0.5, "No NV-bath entropy data available",
                  ha="center", va="center", transform=axis.transAxes)
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        return
    for reset_prob, traces in sorted(grouped.items()):
        stacked = np.stack(traces, axis=0)
        median = np.median(stacked, axis=0)
        q25 = np.percentile(stacked, 25, axis=0)
        q75 = np.percentile(stacked, 75, axis=0)
        cycles = np.arange(1, len(median) + 1)
        line, = axis.plot(
            cycles, median,
            marker="o", linewidth=1.5,
            label=f"reset={reset_prob:.2f}",
        )
        axis.fill_between(cycles, q25, q75, alpha=0.15, color=line.get_color())
    axis.set_xlabel("Cycle")
    axis.set_ylabel("NV-bath linear entropy")
    axis.set_title("NV-bath entanglement vs reset cycles (exact solver)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_physical_units_comparison_plot(analysis: dict[str, Any], path: Path, freq_unit_hz: float = 1e5) -> None:
    """Plot fitted T2 in microseconds vs N_bath, with experimental reference bands."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    from .constants import sim_time_to_microseconds

    figure, axis = plt.subplots(figsize=(7.0, 5.0))

    # Group fit rows by solver type
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in analysis["fit_rows"]:
        label = "exact" if row["solver_type"] == "exact" else f"cluster-{row['cluster_max_size']}"
        grouped.setdefault(label, []).append(row)

    colors = {"exact": "#0f766e", "cluster-1": "#475569", "cluster-2": "#1d4ed8", "cluster-3": "#a16207"}
    for label, rows in sorted(grouped.items()):
        # Average T2 across lambda values for each n_bath
        nbath_t2: dict[int, list[float]] = {}
        nbath_t2_err: dict[int, list[float]] = {}
        for r in rows:
            if np.isfinite(r["T2"]) and r["T2"] > 0:
                nbath_t2.setdefault(r["n_bath"], []).append(r["T2"])
                err = r.get("T2_seed_std", r.get("T2_err", 0.0)) or 0.0
                nbath_t2_err.setdefault(r["n_bath"], []).append(err)
        if not nbath_t2:
            continue
        n_baths = sorted(nbath_t2.keys())
        t2_us = [sim_time_to_microseconds(float(np.mean(nbath_t2[n])), freq_unit_hz) for n in n_baths]
        t2_us_err = [sim_time_to_microseconds(float(np.mean(nbath_t2_err.get(n, [0.0]))), freq_unit_hz) for n in n_baths]
        has_err = any(e > 0 for e in t2_us_err)
        if has_err:
            axis.errorbar(n_baths, t2_us, yerr=t2_us_err, marker="o", linewidth=1.8,
                          capsize=3, color=colors.get(label, "#64748b"), label=label)
        else:
            axis.plot(n_baths, t2_us, marker="o", linewidth=1.8, color=colors.get(label, "#64748b"), label=label)

    # Experimental reference bands
    axis.axhspan(10, 600, alpha=0.08, color="#b45309", label="Natural abundance diamond")
    axis.axhspan(1000, 10000, alpha=0.06, color="#0f766e", label="Isotopically purified")

    axis.set_xlabel(r"$N_{\mathrm{bath}}$")
    axis.set_ylabel(r"$T_2$ ($\mu$s)")
    axis.set_yscale("log")
    axis.set_title("Coherence time in physical units")
    axis.legend(fontsize=7, loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_trajectory_convergence_plot(scan: dict[str, Any], path: Path) -> None:
    """3-panel plot: polarization, coherence, negativity with error bars vs sample count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.5))
    sample_counts = [r["sample_count"] for r in scan["records"]]
    quantities = [
        ("mean_final_polarization", "std_final_polarization", "Final polarization"),
        ("mean_final_coherence", "std_final_coherence", "Final coherence"),
        ("mean_peak_negativity", "std_peak_negativity", "Peak negativity"),
    ]
    colors = ["#0f766e", "#1d4ed8", "#a16207"]
    for ax, (mean_key, std_key, ylabel), color in zip(axes, quantities, colors):
        means = [r[mean_key] for r in scan["records"]]
        stds = [r[std_key] for r in scan["records"]]
        ax.errorbar(sample_counts, means, yerr=stds, marker="o", linewidth=1.5,
                    color=color, capsize=4)
        ax.set_xlabel("Sample count")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2)
    axes[0].set_title("(a) Polarization convergence")
    axes[1].set_title("(b) Coherence convergence")
    axes[2].set_title("(c) Negativity convergence")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_null_model_entanglement_plot(scan: dict[str, Any], path: Path) -> None:
    """2-panel plot: coupled vs decoupled negativity per cycle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    coupled = [r for r in scan["records"] if r["coupling_scale"] == 1.0]
    decoupled = [r for r in scan["records"] if r["coupling_scale"] == 0.0]

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharey=True)
    colors = ["#0f766e", "#1d4ed8", "#a16207", "#9a3412", "#475569"]
    for panel_records, ax, title in [
        (coupled, axes[0], "Coupled (scale=1.0)"),
        (decoupled, axes[1], "Decoupled (scale=0.0)"),
    ]:
        nbath_traces: dict[int, list[list[float]]] = {}
        for r in panel_records:
            nbath_traces.setdefault(r["n_bath"], []).append(r["negativities"])
        for ci, (n_bath, traces) in enumerate(sorted(nbath_traces.items())):
            stacked = np.array(traces, dtype=float)
            mean = np.mean(stacked, axis=0)
            cycles = np.arange(1, len(mean) + 1)
            c = colors[ci % len(colors)]
            ax.plot(cycles, mean, "o-", color=c, linewidth=1.5, label=f"N={n_bath}")
            if stacked.shape[0] > 1:
                std = np.std(stacked, axis=0)
                ax.fill_between(cycles, mean - std, mean + std, alpha=0.15, color=c)
        ax.set_xlabel("Cycle")
        ax.set_title(title)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Bath entanglement negativity")
    figure.suptitle("Null-model entanglement control")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def analyze_solver_t2_bias(analysis: dict[str, Any]) -> dict[str, Any]:
    """Extract T2(exact) vs T2(clustered) per N, compute bias ratio."""
    exact_t2: dict[tuple[int, float], float] = {}
    cluster_t2: dict[tuple[int, float, int], float] = {}
    for row in analysis["fit_rows"]:
        if not np.isfinite(row["T2"]) or row["T2"] <= 0:
            continue
        key_base = (row["n_bath"], row["lambda_bb"])
        if row["solver_type"] == "exact":
            exact_t2[key_base] = row["T2"]
        else:
            cluster_t2[(*key_base, row["cluster_max_size"])] = row["T2"]
    pairs = []
    for (n_bath, lambda_bb, csize), ct2 in cluster_t2.items():
        et2 = exact_t2.get((n_bath, lambda_bb))
        if et2 is not None:
            pairs.append({
                "n_bath": n_bath,
                "lambda_bb": lambda_bb,
                "cluster_max_size": csize,
                "T2_exact": et2,
                "T2_cluster": ct2,
                "bias_ratio": ct2 / et2,
            })
    return {"pairs": pairs}


def save_solver_t2_bias_plot(analysis: dict[str, Any], path: Path) -> None:
    """Scatter T2(exact) vs T2(clustered) colored by N, plus identity line."""
    bias = analyze_solver_t2_bias(analysis)
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    if not bias["pairs"]:
        axis.text(0.5, 0.5, "No exact-vs-cluster pairs available",
                  ha="center", va="center", transform=axis.transAxes)
    else:
        n_baths = sorted(set(p["n_bath"] for p in bias["pairs"]))
        colors_list = ["#0f766e", "#1d4ed8", "#a16207", "#9a3412", "#475569", "#7c2d12"]
        for ci, n_bath in enumerate(n_baths):
            subset = [p for p in bias["pairs"] if p["n_bath"] == n_bath]
            axis.scatter(
                [p["T2_exact"] for p in subset],
                [p["T2_cluster"] for p in subset],
                color=colors_list[ci % len(colors_list)],
                label=f"N={n_bath}", s=40, edgecolors="black", linewidths=0.4,
            )
        all_t2 = [p["T2_exact"] for p in bias["pairs"]] + [p["T2_cluster"] for p in bias["pairs"]]
        lo, hi = min(all_t2) * 0.8, max(all_t2) * 1.2
        axis.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label="identity")
        axis.set_xlim(lo, hi)
        axis.set_ylim(lo, hi)
    axis.set_xlabel(r"$T_2$ (exact)")
    axis.set_ylabel(r"$T_2$ (clustered)")
    axis.set_title("Solver T2 bias: exact vs clustered")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_coupling_strength_table(path: Path) -> None:
    """Generate a LaTeX table mapping distance to NV-13C coupling strength."""
    from .constants import coupling_khz

    path.parent.mkdir(parents=True, exist_ok=True)
    distances = [3.0, 5.0, 7.0, 10.0, 15.0, 20.0]
    lines = [
        r"\begin{tabular}{cc}",
        r"\hline",
        r"$r$ (\AA) & Coupling (kHz) \\",
        r"\hline",
    ]
    for r in distances:
        c = coupling_khz(r)
        lines.append(f"{r:.0f} & {c:.1f} \\\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_nonequilibrium_report_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")


def save_nonequilibrium_report_markdown(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metastability = report["metastability"]
    benchmark = report["benchmark"]
    inference = report["inference"]
    robustness = report["robustness"]
    gates = report["summary"]["gates"]
    strongest_text = "none"
    if metastability["strongest_case"] is not None:
        strongest = metastability["strongest_case"]
        strongest_text = (
            f"sequence={strongest['sequence']}, n_bath={strongest['n_bath']}, "
            f"seed={strongest['bath_seed']}, reset={strongest['reset_probability']}, "
            f"lambda_bb={strongest['lambda_bb']}, span={strongest['polarization_span']:.3e}"
        )
    lines = [
        "# Nonequilibrium NV-13C Reset Platform Report",
        "",
        "## Summary",
        "",
        f"- Metastability records: {metastability['n_records']}",
        f"- Strongest metastability case: {strongest_text}",
        f"- Exact benchmark cases: {benchmark['exact_case_count']}",
        f"- Cluster size 2 beats cluster size 1 in {benchmark['refinement_counts'].get('jump', {}).get('2_over_1', 0)} jump cases and {benchmark['refinement_counts'].get('mean_field', {}).get('2_over_1', 0)} mean-field cases",
        f"- Inference held-out balanced accuracy: {inference['best_rule']['test_balanced_accuracy']:.3f}",
        f"- Inference label: {inference.get('label_score_name', 'n/a')} from {inference.get('label_source', 'n/a')} tail dynamics after cycle {inference.get('early_cycle_count', 0)}",
        (
            f"- Robustness slices passing all gates: {robustness['all_gates_pass_count']} / {robustness['n_slices']}"
            if robustness is not None
            else "- Robustness scan: not yet generated"
        ),
        f"- Recommended claim: {gates['recommended_claim']}",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_nonequilibrium_paper_report_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")


def save_nonequilibrium_paper_report_markdown(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gates = report["summary"]["paper_gates"]
    core = report["dataset"]["core_robustness"]
    lines = [
        "# Paper-First Nonequilibrium NV-13C Dataset Report",
        "",
        "## Summary",
        "",
        f"- Main slice label: {report['summary']['main_slice_label']}",
        f"- Core robustness pass fraction: {core['all_gates_pass_count']} / {core['n_slices']} = {core['robustness_pass_fraction']:.3f}",
        f"- Minimum held-out inference balanced accuracy: {core['min_inference_test_balanced_accuracy']:.3f}",
        f"- Strong-span slices above {gates['span_threshold']:.1e}: {gates['strong_span_count']} / {core['n_slices']}",
        f"- Paper gate passed: {gates['paper_gate_passed']}",
        f"- Recommended claim: {gates['recommended_claim']}",
        "",
        "## Robustness Rows",
        "",
    ]
    for row in core["rows"]:
        lines.append(
            (
                f"- {row['label']}: span={row['strongest_polarization_span']:.3e}, "
                f"inference={row['inference_test_balanced_accuracy']:.3f}, "
                f"jump 2>1 count={row['jump_cluster2_over_1_count']}, "
                f"mean-field 2>1 count={row['mean_field_cluster2_over_1_count']}, "
                f"all gates={row['all_gates_passed']}"
            )
        )
    lines.extend(["", "## Runtime Summary", ""])
    fastest = report["summary"]["fastest_runtime_row"]
    slowest = report["summary"]["slowest_runtime_row"]
    if fastest is not None:
        lines.append(
            f"- Fastest median seconds/sample: solver={fastest['solver']}, c={fastest['cluster_max_size']}, N={fastest['n_bath']}, value={fastest['median_seconds_per_sample']:.3e}"
        )
    if slowest is not None:
        lines.append(
            f"- Slowest median seconds/sample: solver={slowest['solver']}, c={slowest['cluster_max_size']}, N={slowest['n_bath']}, value={slowest['median_seconds_per_sample']:.3e}"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_nonequilibrium_parameter_table_tex(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = report["dataset"]["parameter_rows"]
    lines = [
        r"\begin{tabular}{p{0.34\columnwidth}p{0.58\columnwidth}}",
        r"\hline",
        r"Parameter & Value \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(f"{_latex_escape(str(row['parameter']))} & {_latex_escape(str(row['value']))} \\\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_nonequilibrium_robustness_table_tex(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = report["dataset"]["core_robustness"]["rows"]
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"Slice & Span & Inference & Jump $2>1$ & MF $2>1$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            (
                f"{_latex_escape(str(row['label']))} & "
                f"{row['strongest_polarization_span']:.2e} & "
                f"{row['inference_test_balanced_accuracy']:.3f} & "
                f"{row['jump_cluster2_over_1_count']} & "
                f"{row['mean_field_cluster2_over_1_count']} \\\\"
            )
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_multipartite_entanglement_plot(scan: dict[str, Any], path: Path) -> None:
    """Multi-panel: pairwise negativity, three-tangle, min bipartite negativity vs cycle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    records = scan.get("records", [])
    if not records:
        return

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for record in records:
        exact = record.get("exact")
        if exact is None:
            continue
        n_bath = record.get("n_bath", "?")
        label = f"N={n_bath}, seed={record.get('bath_seed', '?')}"
        cycles = np.array(exact.get("cycle_indices", []), dtype=float)
        if cycles.size == 0:
            continue

        neg = exact.get("post_cycle_bath_entanglement_negativity")
        if neg is not None:
            axes[0].plot(cycles, neg, marker="o", markersize=3, label=label)

        tangle = exact.get("post_cycle_three_tangle")
        if tangle is not None:
            axes[1].plot(cycles, tangle, marker="s", markersize=3, label=label)

        min_bip = exact.get("post_cycle_min_bipartite_negativity")
        if min_bip is not None:
            axes[2].plot(cycles, min_bip, marker="^", markersize=3, label=label)

    titles = ["Pairwise Negativity", "Three-Tangle", "Min Bipartite Negativity"]
    for ax, title in zip(axes, titles):
        ax.set_xlabel("Cycle")
        ax.set_ylabel(title)
        ax.set_title(title)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_cluster_convergence_plot(scan: dict[str, Any], path: Path) -> None:
    """T2(k)/T2(exact) vs cluster size k, one line per N_bath."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    records = scan.get("records", [])
    grouped: dict[int, dict[int, list[float]]] = {}
    for rec in records:
        n_bath = int(rec["n_bath"])
        k = int(rec["cluster_max_size"])
        ratio = rec.get("t2_ratio")
        if ratio is not None and np.isfinite(ratio):
            grouped.setdefault(n_bath, {}).setdefault(k, []).append(ratio)
    colors = ["#0f766e", "#1d4ed8", "#a16207", "#dc2626", "#7c3aed"]
    for idx, (n_bath, by_k) in enumerate(sorted(grouped.items())):
        ks = sorted(by_k.keys())
        means = [float(np.mean(by_k[k])) for k in ks]
        stds = [float(np.std(by_k[k])) for k in ks]
        color = colors[idx % len(colors)]
        axis.errorbar(ks, means, yerr=stds, marker="o", linewidth=1.5, capsize=3,
                      color=color, label=f"N={n_bath}")
    axis.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0, label="Exact")
    axis.set_xlabel("Cluster size k")
    axis.set_ylabel(r"$T_2(k) / T_2(\mathrm{exact})$")
    axis.set_title("Cluster-Size Convergence")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def analyze_multi_sequence_coherence(scan: dict[str, Any]) -> dict[str, Any]:
    """Analyze multi-sequence coherence scan for per-sequence exponents."""
    sequence_fits: dict[str, list[dict[str, float]]] = {}
    for record in scan.get("records", []):
        for seq_result in record.get("sequence_results", []):
            seq = str(seq_result["sequence"])
            fit_data = seq_result.get("fit")
            if fit_data is not None:
                sequence_fits.setdefault(seq, []).append(fit_data)
    exponents: dict[str, dict[str, float]] = {}
    for seq, fits in sequence_fits.items():
        n_vals = [f["n"] for f in fits if np.isfinite(f.get("n", float("nan")))]
        t2_vals = [f["T2"] for f in fits if np.isfinite(f.get("T2", float("nan")))]
        exponents[seq] = {
            "n_exponent": float(np.mean(n_vals)) if n_vals else float("nan"),
            "n_err": float(np.std(n_vals)) if len(n_vals) > 1 else 0.0,
            "T2_mean": float(np.mean(t2_vals)) if t2_vals else float("nan"),
            "T2_std": float(np.std(t2_vals)) if len(t2_vals) > 1 else 0.0,
            "n_seeds": len(n_vals),
        }
    return {
        "sequences": scan.get("sequences", []),
        "exponents": exponents,
    }


def save_multi_sequence_exponent_plot(analysis: dict[str, Any], path: Path) -> None:
    """Plot stretched-exponential exponent n by sequence, with reference lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    sequences = analysis.get("sequences", [])
    exponents = analysis.get("exponents", {})
    colors = {"ramsey": "#0f766e", "hahn": "#1d4ed8", "cpmg-2": "#a16207", "cpmg-4": "#dc2626"}
    for idx, seq in enumerate(sequences):
        entry = exponents.get(seq, {})
        n_val = entry.get("n_exponent", float("nan"))
        n_err = entry.get("n_err", 0.0)
        color = colors.get(seq, "#64748b")
        axis.bar(idx, n_val, yerr=n_err, color=color, capsize=4, label=seq, alpha=0.8)
    axis.axhline(1.0, color="#b45309", linestyle="--", linewidth=1.0, alpha=0.6, label="n=1")
    axis.axhline(2.0, color="#0ea5e9", linestyle="--", linewidth=1.0, alpha=0.6, label="n=2")
    axis.axhline(3.0, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.6, label="n=3")
    axis.set_xticks(range(len(sequences)))
    axis.set_xticklabels(sequences, rotation=30, ha="right")
    axis.set_ylabel("Stretched-exponential exponent n")
    axis.set_title("Multi-Sequence Decoherence Exponent")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_three_way_comparison_plot(scan: dict[str, Any], path: Path) -> None:
    """2-panel: (a) coherence traces, (b) T2 bar chart exact vs gCCE vs clustered."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    records = scan.get("records", [])
    if not records:
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        return

    rec = records[0]
    if rec.get("exact") is not None:
        t = np.array(rec["exact"]["times"], dtype=float)
        c = np.array(rec["exact"]["coherence"], dtype=float)
        axes[0].plot(t, c, linewidth=2, label="Exact", color="#0f766e")
    for approx in rec.get("approximations", []):
        t = np.array(approx["times"], dtype=float)
        c = np.array(approx["coherence"], dtype=float)
        label = approx.get("label", f"k={approx.get('cluster_max_size', '?')}")
        axes[0].plot(t, c, linewidth=1.5, linestyle="--", label=label)
    if rec.get("pycce") is not None:
        t = np.array(rec["pycce"]["times"], dtype=float)
        c = np.array(rec["pycce"]["coherence"], dtype=float)
        axes[0].plot(t, c, linewidth=1.5, linestyle=":", label=f"gCCE-{rec['pycce'].get('order', '?')}", color="#dc2626")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Coherence")
    axes[0].set_title("Coherence Traces")
    axes[0].legend(fontsize=7)

    solver_t2s: dict[str, list[float]] = {}
    for rec in records:
        if rec.get("exact") is not None and rec["exact"].get("fit") is not None:
            solver_t2s.setdefault("Exact", []).append(rec["exact"]["fit"]["T2"])
        for approx in rec.get("approximations", []):
            if approx.get("fit") is not None:
                label = f"Cluster-{approx.get('cluster_max_size', '?')}"
                solver_t2s.setdefault(label, []).append(approx["fit"]["T2"])
        if rec.get("pycce") is not None and rec["pycce"].get("fit") is not None:
            label = f"gCCE-{rec['pycce'].get('order', '?')}"
            solver_t2s.setdefault(label, []).append(rec["pycce"]["fit"]["T2"])
    labels = list(solver_t2s.keys())
    means = [float(np.mean(solver_t2s[l])) for l in labels]
    stds = [float(np.std(solver_t2s[l])) if len(solver_t2s[l]) > 1 else 0.0 for l in labels]
    axes[1].bar(range(len(labels)), means, yerr=stds, capsize=4, alpha=0.8)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1].set_ylabel(r"$T_2$")
    axes[1].set_title(r"$T_2$ Comparison")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_gcce_blind_spot_plot(scan: dict[str, Any], path: Path) -> None:
    """2-row figure: top = gCCE coherence (flat); bottom = bath polarization + negativity evolving.

    Uses median + IQR shading across seeds for the three evolving panels,
    with one representative seed shown as a thin line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    records = scan.get("records", [])
    if not records:
        return

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))

    # --- Top-left: gCCE coherence curves (few smooth lines, keep as-is) ---
    gcce_colors = ["#0f766e", "#1d4ed8", "#a16207", "#dc2626", "#7c3aed", "#64748b"]
    for idx, rec in enumerate(records):
        pycce = rec.get("pycce")
        if pycce is not None:
            t = np.array(pycce["times"], dtype=float)
            c = np.array(pycce["coherence"], dtype=float)
            axes[0, 0].plot(t, c, linewidth=1.5,
                            color=gcce_colors[idx % len(gcce_colors)], alpha=0.6)

    # --- Collect per-cycle arrays for the three evolving panels ---
    all_coherence: list[np.ndarray] = []
    all_polarization: list[np.ndarray] = []
    all_negativity: list[np.ndarray] = []
    ref_cycles: np.ndarray | None = None

    for rec in records:
        exact = rec.get("exact")
        if exact is None:
            continue
        cycles = np.array(exact.get("cycle_indices", []), dtype=float)
        if cycles.size == 0:
            continue
        if ref_cycles is None:
            ref_cycles = cycles
        coh = np.array(exact.get("pre_measurement_coherence", []), dtype=float)
        pol = np.array(exact.get("post_cycle_bath_polarization_z", []), dtype=float)
        neg = np.array(exact.get("post_cycle_bath_entanglement_negativity", []), dtype=float)
        n = min(len(ref_cycles), len(coh), len(pol), len(neg))
        if n > 0:
            all_coherence.append(coh[:n])
            all_polarization.append(pol[:n])
            all_negativity.append(neg[:n])

    if ref_cycles is None or not all_coherence:
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        return

    n = min(len(ref_cycles), *(len(a) for a in all_coherence))
    ref_cycles = ref_cycles[:n]
    coh_arr = np.array([a[:n] for a in all_coherence])
    pol_arr = np.array([a[:n] for a in all_polarization])
    neg_arr = np.array([a[:n] for a in all_negativity])

    def _plot_summary(ax: Any, cycles: np.ndarray, arr: np.ndarray,
                      color: str, label: str) -> None:
        median = np.median(arr, axis=0)
        q25 = np.percentile(arr, 25, axis=0)
        q75 = np.percentile(arr, 75, axis=0)
        ax.fill_between(cycles, q25, q75, alpha=0.25, color=color, label="IQR")
        ax.plot(cycles, median, linewidth=2, color=color, label=f"Median ({label})")
        # Show one representative seed as thin line
        ax.plot(cycles, arr[0], linewidth=0.7, color=color, alpha=0.4,
                linestyle="--", label="Representative seed")

    _plot_summary(axes[0, 1], ref_cycles, coh_arr, "#1d4ed8", "coherence")
    _plot_summary(axes[1, 0], ref_cycles, pol_arr, "#0f766e", "polarization")
    _plot_summary(axes[1, 1], ref_cycles, neg_arr, "#dc2626", "negativity")

    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("Coherence")
    axes[0, 0].set_title("gCCE Coherence (static per cycle)")

    axes[0, 1].set_xlabel("Cycle")
    axes[0, 1].set_ylabel("Coherence")
    axes[0, 1].set_title("Exact Cycle Coherence (evolving)")
    axes[0, 1].legend(fontsize=7)

    axes[1, 0].set_xlabel("Cycle")
    axes[1, 0].set_ylabel("Bath polarization")
    axes[1, 0].set_title("Bath Polarization Drift (invisible to gCCE)")
    axes[1, 0].legend(fontsize=7)

    axes[1, 1].set_xlabel("Cycle")
    axes[1, 1].set_ylabel("Negativity")
    axes[1, 1].set_title("Bath Entanglement (invisible to gCCE)")
    axes[1, 1].legend(fontsize=7)

    figure.suptitle("The gCCE Blind Spot: Bath Evolves While gCCE Stays Static", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_measurement_conditioning_plot(scan: dict[str, Any], path: Path) -> None:
    """3-panel: conditioned vs unconditional negativity, polarization, entropy.

    Uses median + IQR shading across seeds for each measurement mode.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    records = scan.get("records", [])
    if not records:
        return

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Collect arrays per mode
    mode_data: dict[str, dict[str, list[np.ndarray]]] = {
        "conditioned": {"neg": [], "pol": [], "ent": []},
        "unconditional": {"neg": [], "pol": [], "ent": []},
    }
    ref_cycles: np.ndarray | None = None

    for rec in records:
        for mode_key in ("conditioned", "unconditional"):
            data = rec.get(mode_key)
            if data is None:
                continue
            cycles = np.array(data.get("cycle_indices", []), dtype=float)
            if cycles.size == 0:
                continue
            if ref_cycles is None:
                ref_cycles = cycles
            n = min(len(ref_cycles), len(cycles))
            neg = np.array(data.get("post_cycle_bath_entanglement_negativity", []), dtype=float)
            pol = np.array(data.get("post_cycle_bath_polarization_z", []), dtype=float)
            ent = np.array(data.get("post_cycle_bath_entropy_proxy", []), dtype=float)
            n = min(n, len(neg), len(pol), len(ent))
            if n > 0:
                mode_data[mode_key]["neg"].append(neg[:n])
                mode_data[mode_key]["pol"].append(pol[:n])
                mode_data[mode_key]["ent"].append(ent[:n])

    if ref_cycles is None:
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        return

    # Truncate to common length
    min_n = len(ref_cycles)
    for md in mode_data.values():
        for arrs in md.values():
            for a in arrs:
                min_n = min(min_n, len(a))
    ref_cycles = ref_cycles[:min_n]

    mode_styles = {
        "conditioned": {"color": "#1d4ed8", "label": "Conditioned"},
        "unconditional": {"color": "#dc2626", "label": "Unconditional"},
    }
    obs_keys = ["neg", "pol", "ent"]

    for panel_idx, obs_key in enumerate(obs_keys):
        ax = axes[panel_idx]
        for mode_key, style in mode_styles.items():
            arrs = mode_data[mode_key][obs_key]
            if not arrs:
                continue
            arr = np.array([a[:min_n] for a in arrs])
            median = np.median(arr, axis=0)
            q25 = np.percentile(arr, 25, axis=0)
            q75 = np.percentile(arr, 75, axis=0)
            ls = "-" if mode_key == "conditioned" else "--"
            ax.fill_between(ref_cycles, q25, q75, alpha=0.2, color=style["color"])
            ax.plot(ref_cycles, median, linewidth=2, color=style["color"],
                    linestyle=ls, label=style["label"])
            # One representative seed
            ax.plot(ref_cycles, arr[0], linewidth=0.6, color=style["color"],
                    linestyle=ls, alpha=0.35)

    axes[0].set_xlabel("Cycle")
    axes[0].set_ylabel("Negativity")
    axes[0].set_title("Bath Entanglement")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Cycle")
    axes[1].set_ylabel("Bath polarization")
    axes[1].set_title("Polarization Drift")
    axes[1].legend(fontsize=8)

    axes[2].set_xlabel("Cycle")
    axes[2].set_ylabel("Linear entropy")
    axes[2].set_title("Bath Entropy")
    axes[2].legend(fontsize=8)

    figure.suptitle("Measurement Back-Action: Conditioned vs Unconditional", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_bath_state_engineering_plot(scan: dict[str, Any], path: Path) -> None:
    """2x2 grid: protocol-dependent bath state trajectories in (polarization, negativity) space.

    Shows one highlighted representative seed per panel with directional arrows,
    plus remaining seeds as a faint background cloud.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    records = scan.get("records", [])
    if not records:
        return

    # Collect all protocol labels
    protocol_labels = []
    if records:
        for p in records[0].get("protocols", []):
            protocol_labels.append(p.get("label", "?"))

    n_protocols = len(protocol_labels)
    ncols = min(n_protocols, 2)
    nrows = (n_protocols + ncols - 1) // ncols if n_protocols > 0 else 1
    figure, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)

    highlight_color = "#1d4ed8"
    bg_color = "#94a3b8"

    for p_idx, p_label in enumerate(protocol_labels):
        ax = axes[p_idx // ncols, p_idx % ncols]
        ax.set_title(p_label, fontsize=10)
        ax.set_xlabel("Bath polarization")
        ax.set_ylabel("Bath negativity")

        # Collect all trajectories for this protocol
        trajectories: list[tuple[np.ndarray, np.ndarray, str]] = []
        for rec in records:
            n_bath = rec.get("n_bath", "?")
            seed = rec.get("bath_seed", "?")
            protocols = rec.get("protocols", [])
            if p_idx >= len(protocols):
                continue
            p_data = protocols[p_idx].get("exact")
            if p_data is None:
                continue
            pol = np.array(p_data.get("post_cycle_bath_polarization_z", []), dtype=float)
            neg = np.array(p_data.get("post_cycle_bath_entanglement_negativity", []), dtype=float)
            if pol.size and neg.size:
                trajectories.append((pol, neg, f"N={n_bath},s={seed}"))

        if not trajectories:
            continue

        # Background: all seeds as faint thin lines
        for pol, neg, _ in trajectories:
            ax.plot(pol, neg, linewidth=0.5, color=bg_color, alpha=0.3)

        # Highlight: first seed with markers and arrows
        pol0, neg0, lbl0 = trajectories[0]
        ax.plot(pol0, neg0, linewidth=1.8, color=highlight_color, alpha=0.9,
                label=lbl0, zorder=5)
        ax.plot(pol0[0], neg0[0], "s", markersize=7, color=highlight_color,
                zorder=6, label="Start")
        ax.plot(pol0[-1], neg0[-1], "D", markersize=7, color=highlight_color,
                zorder=6, label="End")
        # Add a few direction arrows along the trajectory
        n_pts = len(pol0)
        for frac in [0.25, 0.5, 0.75]:
            i = min(int(frac * n_pts), n_pts - 2)
            ax.annotate("", xy=(pol0[i + 1], neg0[i + 1]),
                        xytext=(pol0[i], neg0[i]),
                        arrowprops=dict(arrowstyle="->", color=highlight_color,
                                        lw=1.5),
                        zorder=5)

        ax.legend(fontsize=7, loc="best")

    # Hide empty subplots
    for p_idx in range(n_protocols, nrows * ncols):
        axes[p_idx // ncols, p_idx % ncols].set_visible(False)

    figure.suptitle("Bath State Engineering: Protocol-Dependent Trajectories", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def predict_nv_frequency_shift(
    coupling_tensors: np.ndarray,
    per_spin_polarization_z: np.ndarray,
    freq_unit_hz: float = 1e5,
) -> dict[str, float]:
    """Predict the NV frequency shift from bath polarization drift.

    Computes delta_omega = sum_alpha A_alpha^{zz} * <I_z^(alpha)>.

    Parameters
    ----------
    coupling_tensors : (n_bath, 3, 3) array
        NV-bath dipolar coupling tensors in simulation frequency units.
    per_spin_polarization_z : (n_bath,) array
        Per-spin z-polarization <I_z^(alpha)>.
    freq_unit_hz : float
        Simulation frequency unit in Hz (default 1e5).

    Returns
    -------
    dict with keys: shift_sim_units, shift_khz, ramsey_phase_rad.
    """
    coupling_tensors = np.asarray(coupling_tensors)
    per_spin_polarization_z = np.asarray(per_spin_polarization_z)
    n_bath = coupling_tensors.shape[0]
    if per_spin_polarization_z.shape != (n_bath,):
        raise ValueError(
            f"per_spin_polarization_z shape {per_spin_polarization_z.shape} "
            f"does not match n_bath={n_bath}"
        )
    # A_zz component of each coupling tensor
    a_zz = coupling_tensors[:, 2, 2]
    shift_sim = float(np.sum(a_zz * per_spin_polarization_z))
    shift_hz = shift_sim * freq_unit_hz
    shift_khz = shift_hz / 1e3
    # Ramsey phase: delta_phi = delta_omega * t_max
    # Use t_max from the simulation (default 5.0 sim units = 5/freq_unit_hz seconds)
    # Express as phase per sim-unit-time, then for typical t_max=5.0:
    # delta_omega in rad/s = shift_sim * 2*pi*freq_unit_hz
    # delta_phi = delta_omega * t_max_seconds = shift_sim * 2*pi*freq_unit_hz * (5.0/freq_unit_hz)
    #           = shift_sim * 2*pi * 5.0
    t_max_sim = 5.0  # typical sensing time in simulation units
    ramsey_phase = shift_sim * 2.0 * np.pi * t_max_sim
    return {
        "shift_sim_units": shift_sim,
        "shift_khz": shift_khz,
        "ramsey_phase_rad": ramsey_phase,
    }


def save_bz_entanglement_crossover_plot(scan: dict[str, Any], path: Path) -> None:
    """Plot negativity vs B_z with disorder shading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(1, 1, figsize=(6, 4.5))
    records = scan.get("records", [])
    b_z_vals = [rec["B_z"] for rec in records]
    mean_neg = [rec["mean_peak_negativity"] for rec in records]
    std_neg = [rec["std_peak_negativity"] for rec in records]
    mean_neg = np.array(mean_neg)
    std_neg = np.array(std_neg)

    ax.plot(b_z_vals, mean_neg, marker="o", color="#0f766e", linewidth=1.5, zorder=3)
    ax.fill_between(
        b_z_vals,
        np.clip(mean_neg - std_neg, 0.0, None),
        mean_neg + std_neg,
        alpha=0.25,
        color="#0f766e",
    )
    ax.set_xscale("symlog", linthresh=1e-7)
    ax.axvline(6e-6, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)
    ax.text(6e-6, ax.get_ylim()[1] * 0.92, r"$B^* \approx 6\;\mu$T", color="#dc2626",
            fontsize=8, ha="left", va="top")
    ax.set_xlabel(r"$B_z$ (T)")
    ax.set_ylabel("Peak negativity (disorder avg.)")
    ax.set_title(r"$B_z$ Entanglement Crossover")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.5)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_experimental_geometry_comparison_plot(scan: dict[str, Any], path: Path) -> None:
    """Plot experimental vs random geometry observables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    exp = scan.get("experimental", {})
    random_records = scan.get("random_records", [])

    exp_exact = exp.get("exact", {})
    exp_cycles = exp_exact.get("cycle_indices", [])
    exp_neg = exp_exact.get("post_cycle_bath_entanglement_negativity", [])
    exp_pol = exp_exact.get("post_cycle_bath_polarization_z", [])
    exp_coh = exp_exact.get("pre_measurement_coherence", [])

    # Panel 1: Negativity
    axes[0].plot(exp_cycles, exp_neg, "o-", color="#dc2626", label="Experimental", linewidth=1.5, zorder=3)
    for rec in random_records:
        r_exact = rec.get("exact", {})
        r_cycles = r_exact.get("cycle_indices", [])
        r_neg = r_exact.get("post_cycle_bath_entanglement_negativity", [])
        axes[0].plot(r_cycles, r_neg, "s--", color="#6b7280", alpha=0.5, linewidth=0.8)
    axes[0].set_xlabel("Cycle")
    axes[0].set_ylabel("Negativity")
    axes[0].set_title("Bath Entanglement")
    axes[0].legend(fontsize=8)

    # Panel 2: Polarization
    axes[1].plot(exp_cycles, exp_pol, "o-", color="#dc2626", label="Experimental", linewidth=1.5, zorder=3)
    for rec in random_records:
        r_exact = rec.get("exact", {})
        r_cycles = r_exact.get("cycle_indices", [])
        r_pol = r_exact.get("post_cycle_bath_polarization_z", [])
        axes[1].plot(r_cycles, r_pol, "s--", color="#6b7280", alpha=0.5, linewidth=0.8)
    axes[1].set_xlabel("Cycle")
    axes[1].set_ylabel(r"$\langle I_z \rangle$")
    axes[1].set_title("Bath Polarization")

    # Panel 3: Coherence
    axes[2].plot(exp_cycles, exp_coh, "o-", color="#dc2626", label="Experimental", linewidth=1.5, zorder=3)
    for rec in random_records:
        r_exact = rec.get("exact", {})
        r_cycles = r_exact.get("cycle_indices", [])
        r_coh = r_exact.get("pre_measurement_coherence", [])
        axes[2].plot(r_cycles, r_coh, "s--", color="#6b7280", alpha=0.5, linewidth=0.8)
    axes[2].set_xlabel("Cycle")
    axes[2].set_ylabel("Coherence")
    axes[2].set_title("NV Coherence")

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_entanglement_scaling_plot(data: dict[str, Any], path: Path) -> None:
    """Two-panel figure: (a) total negativity vs N, (b) per-pair negativity vs N (log-log).

    *data* should have key "points", a list of dicts with keys:
        n_bath, total_negativity, mean_per_pair_negativity
    Each point may optionally carry a "seed" key for scatter display.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    points = data.get("points", [])
    if not points:
        return

    # Group by n_bath
    by_n: dict[int, list[dict]] = {}
    for p in points:
        by_n.setdefault(int(p["n_bath"]), []).append(p)

    n_vals = sorted(by_n.keys())
    total_means = [float(np.mean([p["total_negativity"] for p in by_n[n]])) for n in n_vals]
    per_pair_means = [float(np.mean([p["mean_per_pair_negativity"] for p in by_n[n]])) for n in n_vals]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Panel (a): Total negativity vs N
    for n in n_vals:
        vals = [p["total_negativity"] for p in by_n[n]]
        axes[0].scatter([n] * len(vals), vals, color="#1d4ed8", alpha=0.35, s=25, zorder=2)
    axes[0].plot(n_vals, total_means, "o-", color="#1d4ed8", linewidth=1.8, zorder=3, label="Mean")
    # Error bars (1 sigma)
    total_stds = [float(np.std([p["total_negativity"] for p in by_n[n]])) for n in n_vals]
    axes[0].fill_between(
        n_vals,
        [m - s for m, s in zip(total_means, total_stds)],
        [m + s for m, s in zip(total_means, total_stds)],
        alpha=0.12, color="#1d4ed8", zorder=1,
    )
    # Log(N) fit line
    log_n = np.log(np.array(n_vals, dtype=float))
    total_arr = np.array(total_means)
    fit_coeffs = np.polyfit(log_n, total_arr, 1)
    n_fit = np.linspace(n_vals[0], n_vals[-1], 100)
    fit_results = data.get("fit_results", {})
    log_r2 = fit_results.get("log", {}).get("r2", None)
    log_label = rf"${fit_coeffs[0]:.2f}\,\ln N {fit_coeffs[1]:+.2f}$"
    if log_r2 is not None:
        log_label += rf" ($R^2={log_r2:.3f}$)"
    axes[0].plot(n_fit, fit_coeffs[0] * np.log(n_fit) + fit_coeffs[1], "--", color="#dc2626", linewidth=1.2,
                 label=log_label)
    # Power-law fit line (if fit_results available)
    power_fit = fit_results.get("power", {})
    if power_fit and not np.isnan(power_fit.get("c", float("nan"))):
        c, d = power_fit["c"], power_fit["d"]
        power_r2 = power_fit.get("r2", None)
        power_label = rf"${c:.2f}\,N^{{{d:.2f}}}$"
        if power_r2 is not None:
            power_label += rf" ($R^2={power_r2:.3f}$)"
        axes[0].plot(n_fit, c * n_fit ** d, "--", color="#2563eb", linewidth=1.2, label=power_label)
        # Annotation for model preference
        delta_aic = fit_results.get("delta_aic", 0.0)
        if abs(delta_aic) > 0.01:
            preferred = "log" if delta_aic > 0 else "power-law"
            axes[0].text(0.03, 0.97, rf"$\Delta$AIC = {delta_aic:.1f} (favors {preferred})",
                         transform=axes[0].transAxes, fontsize=7, verticalalignment="top",
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))
    axes[0].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[0].set_ylabel(r"Total negativity $\mathcal{N}_{\mathrm{total}}$")
    axes[0].set_title(r"(a) Total entanglement grows with bath size")
    axes[0].legend(fontsize=7)

    # Panel (b): Per-pair negativity vs N (log-log)
    for n in n_vals:
        vals = [p["mean_per_pair_negativity"] for p in by_n[n]]
        axes[1].scatter([n] * len(vals), vals, color="#0f766e", alpha=0.35, s=25, zorder=2)
    axes[1].plot(n_vals, per_pair_means, "o-", color="#0f766e", linewidth=1.8, zorder=3, label="Mean")
    # 1/N reference line
    n_arr = np.array(n_vals, dtype=float)
    ref_scale = per_pair_means[0] * n_vals[0]  # anchor to first point
    axes[1].plot(n_arr, ref_scale / n_arr, "--", color="#64748b", linewidth=1.0, label=r"$1/N$ reference")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$N_{\mathrm{bath}}$")
    axes[1].set_ylabel(r"Mean per-pair negativity $\bar{\mathcal{N}}$")
    axes[1].set_title(r"(b) Per-pair entanglement: ${\sim}N^{-2/3}$ scaling")
    axes[1].legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_negativity_trajectory_plot(data: dict[str, Any], path: Path) -> None:
    """Plot cycle-by-cycle total negativity trajectories for representative N values.

    *data* should have key "points", a list of dicts with keys:
        n_bath, negativity_trajectory (list of per-pair neg per cycle)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    points = data.get("points", [])
    if not points:
        return

    # Group by n_bath
    by_n: dict[int, list] = {}
    for p in points:
        n = int(p["n_bath"])
        traj = p.get("negativity_trajectory", [])
        if traj:
            by_n.setdefault(n, []).append(traj)

    # Select representative N values
    all_n = sorted(by_n.keys())
    representative = [n for n in [3, 6, 9, 12] if n in all_n]
    if not representative:
        representative = all_n[:4]

    colors = ["#1d4ed8", "#0f766e", "#d97706", "#dc2626"]
    figure, ax = plt.subplots(1, 1, figsize=(7, 4.5))

    for idx, n in enumerate(representative):
        trajs = by_n[n]
        n_pairs = n * (n - 1) // 2
        color = colors[idx % len(colors)]
        # Plot individual seeds
        for traj in trajs:
            total_traj = np.array(traj) * n_pairs
            cycles = np.arange(1, len(total_traj) + 1)
            ax.plot(cycles, total_traj, color=color, alpha=0.15, linewidth=0.8)
        # Plot mean
        max_len = max(len(t) for t in trajs)
        padded = np.full((len(trajs), max_len), np.nan)
        for i, t in enumerate(trajs):
            padded[i, :len(t)] = np.array(t) * n_pairs
        mean_traj = np.nanmean(padded, axis=0)
        cycles = np.arange(1, max_len + 1)
        ax.plot(cycles, mean_traj, color=color, linewidth=2.0, label=f"$N = {n}$")

    ax.set_xlabel("Cycle index")
    ax.set_ylabel(r"Total negativity $\mathcal{N}_{\mathrm{total}}$")
    ax.set_title("Cycle-by-cycle total negativity")
    ax.legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_multipartite_entanglement_plot(data: dict[str, Any], path: Path) -> None:
    """Plot three-tangle and min bipartite negativity trajectories.

    *data* should have key "records", a list of dicts with keys:
        n_bath, seed, three_tangle_trajectory (optional), min_bipartite_negativity_trajectory
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    records = data.get("records", [])
    if not records:
        return

    # Separate N=3 (has three-tangle) and N=4
    n3_records = [r for r in records if r["n_bath"] == 3]
    n4_records = [r for r in records if r["n_bath"] == 4]

    has_three_tangle = any(r.get("three_tangle_trajectory") for r in n3_records)

    n_panels = 2 if has_three_tangle else 1
    figure, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.5))
    if n_panels == 1:
        axes = [axes]

    panel_idx = 0

    # Panel (a): Three-tangle for N=3
    if has_three_tangle:
        ax = axes[panel_idx]
        for r in n3_records:
            traj = r.get("three_tangle_trajectory", [])
            if traj:
                cycles = np.arange(1, len(traj) + 1)
                ax.plot(cycles, traj, color="#1d4ed8", alpha=0.25, linewidth=0.8)
        # Mean
        trajs = [r["three_tangle_trajectory"] for r in n3_records if r.get("three_tangle_trajectory")]
        if trajs:
            max_len = max(len(t) for t in trajs)
            padded = np.full((len(trajs), max_len), np.nan)
            for i, t in enumerate(trajs):
                padded[i, :len(t)] = t
            mean_traj = np.nanmean(padded, axis=0)
            std_traj = np.nanstd(padded, axis=0)
            cycles = np.arange(1, max_len + 1)
            ax.plot(cycles, mean_traj, color="#1d4ed8", linewidth=2.0, label="Mean")
            ax.fill_between(cycles, mean_traj - std_traj, mean_traj + std_traj,
                            color="#1d4ed8", alpha=0.12)
        ax.set_xlabel("Cycle index")
        ax.set_ylabel(r"Three-tangle $\tau$")
        ax.set_title(r"(a) Three-tangle ($N = 3$)")
        ax.legend(fontsize=8)
        panel_idx += 1

    # Panel (b): Min bipartite negativity for N=3,4
    ax = axes[panel_idx]
    panel_label = "(b)" if has_three_tangle else "(a)"
    for n, recs, color, label in [(3, n3_records, "#1d4ed8", "$N=3$"),
                                   (4, n4_records, "#0f766e", "$N=4$")]:
        for r in recs:
            traj = r.get("min_bipartite_negativity_trajectory", [])
            if traj:
                cycles = np.arange(1, len(traj) + 1)
                ax.plot(cycles, traj, color=color, alpha=0.2, linewidth=0.8)
        trajs = [r["min_bipartite_negativity_trajectory"] for r in recs
                 if r.get("min_bipartite_negativity_trajectory")]
        if trajs:
            max_len = max(len(t) for t in trajs)
            padded = np.full((len(trajs), max_len), np.nan)
            for i, t in enumerate(trajs):
                padded[i, :len(t)] = t
            mean_traj = np.nanmean(padded, axis=0)
            std_traj = np.nanstd(padded, axis=0)
            cycles = np.arange(1, max_len + 1)
            ax.plot(cycles, mean_traj, color=color, linewidth=2.0, label=label)
            ax.fill_between(cycles, mean_traj - std_traj, mean_traj + std_traj,
                            color=color, alpha=0.12)
    ax.set_xlabel("Cycle index")
    ax.set_ylabel(r"Min bipartite negativity")
    ax.set_title(f"{panel_label} Min bipartite negativity")
    ax.legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_secular_comparison_plot(scan: dict[str, Any], path: Path) -> None:
    """Plot secular vs non-secular coherence and entanglement vs B_z."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    records = scan.get("records", [])
    b_z_vals, coherence_diff, entanglement_diff = [], [], []
    for rec in records:
        b_z_vals.append(rec.get("B_z", 0.0))
        sec = rec.get("secular", {})
        nonsec = rec.get("nonsecular", {})
        coherence_diff.append(abs(sec.get("final_coherence", 0.0) - nonsec.get("final_coherence", 0.0)))
        entanglement_diff.append(abs(sec.get("peak_negativity", 0.0) - nonsec.get("peak_negativity", 0.0)))
    axes[0].plot(b_z_vals, coherence_diff, marker="o", color="#0f766e")
    axes[0].set_xlabel(r"$B_z$ (T)")
    axes[0].set_ylabel("Coherence difference")
    axes[0].set_title("Secular vs Non-secular: Coherence")
    axes[1].plot(b_z_vals, entanglement_diff, marker="s", color="#1d4ed8")
    axes[1].set_xlabel(r"$B_z$ (T)")
    axes[1].set_ylabel("Negativity difference")
    axes[1].set_title("Secular vs Non-secular: Entanglement")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
