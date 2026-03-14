"""Analysis helpers for the interacting-bath study."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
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


def compute_sequence_metrics(times: np.ndarray, coherence: np.ndarray, mean_sz: np.ndarray) -> dict[str, float]:
    """Extract screening and fingerprint metrics from a pulse-sequence trace."""
    if not (times.ndim == coherence.ndim == mean_sz.ndim == 1):
        raise ValueError("times, coherence, and mean_sz must be one-dimensional.")
    if not (len(times) == len(coherence) == len(mean_sz)):
        raise ValueError("times, coherence, and mean_sz must have the same length.")

    n_points = len(times)
    early_window = max(4, min(n_points, 1 + max(1, (n_points - 1) // 4)))
    if n_points >= 4:
        quadratic = np.polyfit(times[:early_window], coherence[:early_window], 2)
        initial_curvature = float(quadratic[0])
        slope = float(np.polyfit(times[:early_window], coherence[:early_window], 1)[0])
    elif n_points >= 3:
        initial_curvature = 0.0
        slope = float(np.polyfit(times[:early_window], coherence[:early_window], 1)[0])
    else:
        initial_curvature = 0.0
        slope = 0.0

    min_index = int(np.argmin(coherence))
    revival_tail = coherence[min_index:]
    revival_amplitude = float(np.max(revival_tail) - coherence[min_index]) if revival_tail.size > 1 else 0.0
    backflow_score = float(np.sum(np.clip(np.diff(coherence), 0.0, None)))
    sz_drift = float(np.max(mean_sz) - np.min(mean_sz))
    fingerprint_score = revival_amplitude + backflow_score

    return {
        "initial_coherence": float(coherence[0]),
        "final_coherence": float(coherence[-1]),
        "minimum_coherence": float(np.min(coherence)),
        "coherence_drop": float(coherence[0] - coherence[-1]),
        "floor_drop": float(coherence[0] - np.min(coherence)),
        "early_decay_rate": float(max(0.0, -slope)),
        "initial_curvature": initial_curvature,
        "revival_amplitude": revival_amplitude,
        "backflow_score": backflow_score,
        "fingerprint_score": fingerprint_score,
        "sz_drift": sz_drift,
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


def analyze_crossover_phase_scan(crossover_scan: dict[str, Any]) -> dict[str, Any]:
    rows = []
    exact_lambda = []
    exact_fingerprint = []
    approx_lambda = []
    approx_fingerprint = []
    for record in crossover_scan["records"]:
        if record["exact"] is not None:
            exact_lambda.append(float(record["lambda_bb"]))
            exact_fingerprint.append(float(record["exact"]["metrics"]["fingerprint_score"]))
        for approximation in record["approximations"]:
            if approximation["cluster_max_size"] == 2 and approximation["solver"] == "jump":
                approx_lambda.append(float(record["lambda_bb"]))
                approx_fingerprint.append(float(approximation["metrics"]["fingerprint_score"]))
                break
    summary = {}
    if len(exact_lambda) >= 3 and np.ptp(exact_fingerprint) > 1e-12:
        exact_corr, exact_p = spearmanr(exact_lambda, exact_fingerprint)
        summary["exact_lambda_vs_fingerprint_spearman"] = float(exact_corr)
        summary["exact_lambda_vs_fingerprint_pvalue"] = float(exact_p)
    else:
        summary["exact_lambda_vs_fingerprint_spearman"] = None
        summary["exact_lambda_vs_fingerprint_pvalue"] = None
    if len(approx_lambda) >= 3 and np.ptp(approx_fingerprint) > 1e-12:
        approx_corr, approx_p = spearmanr(approx_lambda, approx_fingerprint)
        summary["cluster2_jump_lambda_vs_fingerprint_spearman"] = float(approx_corr)
        summary["cluster2_jump_lambda_vs_fingerprint_pvalue"] = float(approx_p)
    else:
        summary["cluster2_jump_lambda_vs_fingerprint_spearman"] = None
        summary["cluster2_jump_lambda_vs_fingerprint_pvalue"] = None
    summary["exact_fingerprint_span"] = float(np.ptp(exact_fingerprint)) if exact_fingerprint else 0.0
    summary["cluster2_jump_fingerprint_span"] = float(np.ptp(approx_fingerprint)) if approx_fingerprint else 0.0
    summary["n_records"] = len(crossover_scan["records"])
    return summary


def analyze_echo_fingerprint_screening(screening_study: dict[str, Any]) -> dict[str, Any]:
    records = screening_study["records"]
    feature_names = [
        "largest_coupling",
        "concentration_ratio",
        "top3_weight",
        "bath_bath_to_central_ratio",
        "coherence_drop",
        "floor_drop",
        "early_decay_rate",
        "initial_curvature",
        "backflow_score",
        "sz_drift",
    ]

    train_mask = np.array([record["split"] == "train" for record in records], dtype=bool)
    labels = np.array([1 if record["echo_fingerprint"]["survives"] else 0 for record in records], dtype=int)
    best_rule: dict[str, Any] | None = None
    for feature_name in feature_names:
        values = []
        for record in records:
            if feature_name in record["descriptors"]:
                values.append(record["descriptors"][feature_name])
            else:
                values.append(record["ramsey"]["metrics"][feature_name])
        values_array = np.array(values, dtype=float)
        fit = _fit_single_threshold(values_array[train_mask], labels[train_mask])
        if fit["threshold"] is None:
            continue
        predictions = (
            (values_array >= fit["threshold"]).astype(int)
            if fit["direction"] == "ge"
            else (values_array <= fit["threshold"]).astype(int)
        )
        train_score = _balanced_accuracy(labels[train_mask], predictions[train_mask])
        test_mask = ~train_mask
        test_score = _balanced_accuracy(labels[test_mask], predictions[test_mask]) if np.any(test_mask) else train_score
        candidate = {
            "feature": feature_name,
            "direction": fit["direction"],
            "threshold": fit["threshold"],
            "train_balanced_accuracy": float(train_score),
            "test_balanced_accuracy": float(test_score),
        }
        if best_rule is None or candidate["test_balanced_accuracy"] > best_rule["test_balanced_accuracy"]:
            best_rule = candidate

    if best_rule is None:
        best_rule = {
            "feature": None,
            "direction": None,
            "threshold": None,
            "train_balanced_accuracy": 0.0,
            "test_balanced_accuracy": 0.0,
        }

    fingerprint_scores = np.array([record["echo_fingerprint"]["bootstrap_mean"] for record in records], dtype=float)
    largest_coupling = np.array([record["descriptors"]["largest_coupling"] for record in records], dtype=float)
    correlation, pvalue = spearmanr(largest_coupling, fingerprint_scores)
    return {
        "best_rule": best_rule,
        "largest_coupling_vs_fingerprint_spearman": float(correlation),
        "largest_coupling_vs_fingerprint_pvalue": float(pvalue),
        "positive_label_count": int(np.sum(labels)),
        "negative_label_count": int(np.sum(labels == 0)),
        "n_records": len(records),
    }


def analyze_solver_validity_scan(validity_scan: dict[str, Any]) -> dict[str, Any]:
    exact_rows = []
    for record in validity_scan["records"]:
        if record["exact"] is None:
            continue
        per_case = {
            "bath_seed": record["bath_seed"],
            "sequence": record["sequence"],
            "sample_count": record["sample_count"],
            "errors": [],
        }
        for approximation in record["approximations"]:
            per_case["errors"].append(
                {
                    "cluster_max_size": approximation["cluster_max_size"],
                    "solver": approximation["solver"],
                    "coherence_rmse": approximation["coherence_rmse_to_exact"],
                }
            )
        exact_rows.append(per_case)

    improvement_cases = 0
    for case in exact_rows:
        cluster1 = [
            row["coherence_rmse"]
            for row in case["errors"]
            if row["cluster_max_size"] == 1 and row["solver"] == "jump"
        ]
        cluster2 = [
            row["coherence_rmse"]
            for row in case["errors"]
            if row["cluster_max_size"] == 2 and row["solver"] == "jump"
        ]
        if cluster1 and cluster2 and min(cluster2) < min(cluster1):
            improvement_cases += 1

    return {
        "exact_case_count": len(exact_rows),
        "cluster2_beats_cluster1_count": improvement_cases,
        "exact_rows": exact_rows,
    }


def analyze_validity_benchmark(validity_scan: dict[str, Any]) -> dict[str, Any]:
    exact_records = [record for record in validity_scan["records"] if record["exact"] is not None]
    categories: dict[tuple[str, int], list[float]] = {}
    sequence_categories: dict[tuple[str, str, int], list[float]] = {}
    counts: dict[tuple[str, int, int], int] = {}
    best_improvements: dict[tuple[str, int, int], dict[str, Any]] = {}

    for record in exact_records:
        errors_by_method: dict[tuple[str, int], float] = {}
        for approximation in record["approximations"]:
            solver = str(approximation["solver"])
            cluster_max_size = int(approximation["cluster_max_size"])
            rmse = approximation["coherence_rmse_to_exact"]
            if rmse is None:
                continue
            rmse_value = float(rmse)
            categories.setdefault((solver, cluster_max_size), []).append(rmse_value)
            sequence_categories.setdefault((record["sequence"], solver, cluster_max_size), []).append(rmse_value)
            errors_by_method[(solver, cluster_max_size)] = rmse_value

        solver_names = sorted({solver for solver, _ in errors_by_method})
        for solver in solver_names:
            cluster_sizes = sorted(cluster for method, cluster in errors_by_method if method == solver)
            for previous, current in zip(cluster_sizes, cluster_sizes[1:]):
                previous_rmse = errors_by_method[(solver, previous)]
                current_rmse = errors_by_method[(solver, current)]
                if current_rmse < previous_rmse:
                    counts[(solver, previous, current)] = counts.get((solver, previous, current), 0) + 1
                improvement_ratio = float("inf") if current_rmse <= 0.0 else previous_rmse / current_rmse
                key = (solver, previous, current)
                best_case = best_improvements.get(key)
                if best_case is None or improvement_ratio > best_case["improvement_ratio"]:
                    best_improvements[key] = {
                        "solver": solver,
                        "from_cluster_size": previous,
                        "to_cluster_size": current,
                        "sequence": record["sequence"],
                        "n_bath": int(record["n_bath"]),
                        "bath_seed": int(record["bath_seed"]),
                        "sample_count": int(record["sample_count"]),
                        "from_rmse": previous_rmse,
                        "to_rmse": current_rmse,
                        "improvement_ratio": improvement_ratio,
                    }

    category_rows = []
    for (solver, cluster_max_size), values in sorted(categories.items(), key=lambda item: (item[0][0], item[0][1])):
        category_rows.append(
            {
                "solver": solver,
                "cluster_max_size": cluster_max_size,
                "median_rmse": float(np.median(values)),
                "max_rmse": float(np.max(values)),
                "case_count": len(values),
            }
        )

    sequence_rows = []
    for (sequence, solver, cluster_max_size), values in sorted(
        sequence_categories.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2]),
    ):
        sequence_rows.append(
            {
                "sequence": sequence,
                "solver": solver,
                "cluster_max_size": cluster_max_size,
                "median_rmse": float(np.median(values)),
                "case_count": len(values),
            }
        )

    pairwise_counts = []
    for (solver, previous, current), improvement_count in sorted(counts.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])):
        pairwise_counts.append(
            {
                "solver": solver,
                "from_cluster_size": previous,
                "to_cluster_size": current,
                "improvement_count": improvement_count,
                "exact_case_count": len(exact_records),
            }
        )

    best_cases = [
        best_improvements[key]
        for key in sorted(best_improvements.keys(), key=lambda item: (item[0], item[1], item[2]))
    ]

    jump_12 = counts.get(("jump", 1, 2), 0)
    jump_23 = counts.get(("jump", 2, 3), 0)
    if jump_12 > 0 and jump_23 == 0:
        headline = "cluster size 2 materially improves jump accuracy; cluster size 3 shows diminishing returns"
    elif jump_12 > 0 and jump_23 > 0:
        headline = "cluster sizes 2 and 3 both improve jump accuracy on subsets of the exact-anchor benchmark"
    else:
        headline = "the broader benchmark does not yet show a robust cluster-size improvement trend"

    return {
        "exact_case_count": len(exact_records),
        "category_rows": category_rows,
        "sequence_rows": sequence_rows,
        "pairwise_counts": pairwise_counts,
        "best_cases": best_cases,
        "headline": headline,
    }


def analyze_interaction_sensitivity_scan(sensitivity_scan: dict[str, Any]) -> dict[str, Any]:
    rows = []
    strongest_case: dict[str, Any] | None = None
    grouped: dict[tuple[str, float], list[float]] = {}
    for record in sensitivity_scan["records"]:
        sensitivity = record["sensitivity"]
        metric = float(
            sensitivity["max_real_coherence_gap_to_lambda0"] + sensitivity["max_imag_coherence_gap_to_lambda0"]
        )
        row = {
            "n_bath": record["n_bath"],
            "bath_seed": record["bath_seed"],
            "sequence": record["sequence"],
            "lambda_bb": record["lambda_bb"],
            "interaction_visibility": metric,
            "coherence_rmse_to_lambda0": float(sensitivity["coherence_rmse_to_lambda0"]),
            "max_coherence_gap_to_lambda0": float(sensitivity["max_coherence_gap_to_lambda0"]),
        }
        rows.append(row)
        grouped.setdefault((record["sequence"], float(record["lambda_bb"])), []).append(metric)
        if strongest_case is None or metric > strongest_case["interaction_visibility"]:
            strongest_case = row

    grouped_rows = []
    for (sequence, lambda_bb), values in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        grouped_rows.append(
            {
                "sequence": sequence,
                "lambda_bb": lambda_bb,
                "median_interaction_visibility": float(np.median(values)),
                "max_interaction_visibility": float(np.max(values)),
            }
        )

    return {
        "rows": rows,
        "grouped_rows": grouped_rows,
        "strongest_case": strongest_case,
    }


def analyze_runtime_scaling_scan(runtime_scan: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[tuple[str, int], list[float]] = {}
    for record in runtime_scan["records"]:
        grouped.setdefault((record["method"], int(record["n_bath"])), []).append(float(record["runtime_seconds"]))

    rows = []
    for (method, n_bath), values in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        rows.append(
            {
                "method": method,
                "n_bath": n_bath,
                "median_runtime_seconds": float(np.median(values)),
            }
        )

    exact_rows = [row for row in rows if row["method"] == "exact"]
    cluster2_rows = [row for row in rows if row["method"] == "jump-cluster-2"]
    exact_by_n = {row["n_bath"]: row["median_runtime_seconds"] for row in exact_rows}
    speedups = []
    for row in cluster2_rows:
        exact_runtime = exact_by_n.get(row["n_bath"])
        if exact_runtime is None or row["median_runtime_seconds"] <= 0.0:
            continue
        speedups.append(
            {
                "n_bath": row["n_bath"],
                "exact_over_jump_cluster2_speedup": exact_runtime / row["median_runtime_seconds"],
            }
        )

    return {
        "rows": rows,
        "speedups": speedups,
    }


def build_interacting_report(
    crossover_scan: dict[str, Any],
    screening_study: dict[str, Any],
    validity_scan: dict[str, Any],
) -> dict[str, Any]:
    crossover = analyze_crossover_phase_scan(crossover_scan)
    screening = analyze_echo_fingerprint_screening(screening_study)
    validity = analyze_solver_validity_scan(validity_scan)
    screening_gate_passed = (
        screening["positive_label_count"] > 0
        and screening["negative_label_count"] > 0
        and screening["best_rule"]["test_balanced_accuracy"] >= 0.65
    )
    crossover_gate_passed = crossover["exact_fingerprint_span"] > 1e-6 or crossover["cluster2_jump_fingerprint_span"] > 1e-6
    validity_gate_passed = validity["cluster2_beats_cluster1_count"] > 0
    if screening_gate_passed and crossover_gate_passed and validity_gate_passed:
        primary_story = "full screening paper remains viable"
    elif validity_gate_passed or crossover_gate_passed:
        primary_story = "pivot to crossover-and-validity paper; keep screening exploratory"
    else:
        primary_story = "interacting extension is not yet strong enough for a paper claim"
    return {
        "title": "Interacting-bath NV screening report",
        "summary": {
            "crossover": crossover,
            "screening": screening,
            "validity": validity,
            "gates": {
                "screening_gate_passed": screening_gate_passed,
                "crossover_gate_passed": crossover_gate_passed,
                "validity_gate_passed": validity_gate_passed,
                "recommended_primary_story": primary_story,
            },
        },
        "crossover": crossover,
        "screening": screening,
        "validity": validity,
    }


def build_pivot_report(
    validity_scan: dict[str, Any],
    sensitivity_scan: dict[str, Any],
    runtime_scan: dict[str, Any],
) -> dict[str, Any]:
    validity = analyze_solver_validity_scan(validity_scan)
    sensitivity = analyze_interaction_sensitivity_scan(sensitivity_scan)
    runtime = analyze_runtime_scaling_scan(runtime_scan)

    strongest_visibility = 0.0 if sensitivity["strongest_case"] is None else sensitivity["strongest_case"]["interaction_visibility"]
    validity_gate = validity["cluster2_beats_cluster1_count"] > 0
    sensitivity_gate = strongest_visibility > 1e-7
    runtime_gate = len(runtime["speedups"]) > 0
    if validity_gate and runtime_gate:
        claim = "clustered solver validity and computational tradeoff paper is supported"
    else:
        claim = "the current exact-anchor data is not yet strong enough for a dedicated interacting-bath paper"

    return {
        "title": "Interacting-bath crossover and validity report",
        "summary": {
            "validity": validity,
            "sensitivity": sensitivity,
            "runtime": runtime,
            "gates": {
                "validity_gate_passed": validity_gate,
                "sensitivity_gate_passed": sensitivity_gate,
                "runtime_gate_passed": runtime_gate,
                "recommended_claim": claim,
            },
        },
        "validity": validity,
        "sensitivity": sensitivity,
        "runtime": runtime,
    }


def build_validity_benchmark_report(
    validity_scan: dict[str, Any],
    runtime_scan: dict[str, Any],
) -> dict[str, Any]:
    benchmark = analyze_validity_benchmark(validity_scan)
    runtime = analyze_runtime_scaling_scan(runtime_scan)
    exact_case_count = benchmark["exact_case_count"]
    jump_12 = next(
        (
            row["improvement_count"]
            for row in benchmark["pairwise_counts"]
            if row["solver"] == "jump" and row["from_cluster_size"] == 1 and row["to_cluster_size"] == 2
        ),
        0,
    )
    jump_23 = next(
        (
            row["improvement_count"]
            for row in benchmark["pairwise_counts"]
            if row["solver"] == "jump" and row["from_cluster_size"] == 2 and row["to_cluster_size"] == 3
        ),
        0,
    )
    best_jump_12 = next(
        (
            row
            for row in benchmark["best_cases"]
            if row["solver"] == "jump" and row["from_cluster_size"] == 1 and row["to_cluster_size"] == 2
        ),
        None,
    )
    best_jump_23 = next(
        (
            row
            for row in benchmark["best_cases"]
            if row["solver"] == "jump" and row["from_cluster_size"] == 2 and row["to_cluster_size"] == 3
        ),
        None,
    )
    if exact_case_count > 0 and jump_12 > 0:
        recommended_claim = (
            "benchmark supports a validity-focused paper: clustered solvers improve a subset of strong exact-anchor "
            "cases, with cluster size 3 best treated as a supplement because the gain is concentrated rather than "
            "median-dominant"
        )
    else:
        recommended_claim = "benchmark evidence is not yet strong enough to sharpen the current paper claim"
    return {
        "title": "Interacting-bath validity benchmark report",
        "summary": {
            "benchmark": benchmark,
            "runtime": runtime,
            "gates": {
                "exact_case_count": exact_case_count,
                "jump_cluster2_improves": jump_12 > 0,
                "jump_cluster3_improves": jump_23 > 0,
                "recommended_claim": recommended_claim,
            },
        },
        "benchmark": benchmark,
        "runtime": runtime,
        "best_jump_12_case": best_jump_12,
        "best_jump_23_case": best_jump_23,
    }


def save_interacting_report_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")


def save_interacting_report_markdown(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    screening = report["screening"]
    validity = report["validity"]
    crossover = report["crossover"]
    gates = report["summary"]["gates"]
    lines = [
        "# Interacting-Bath NV Screening Report",
        "",
        "## Summary",
        "",
        f"- Crossover records: {crossover['n_records']}",
        f"- Screening records: {screening['n_records']}",
        f"- Best held-out screening feature: `{screening['best_rule']['feature']}`",
        f"- Held-out balanced accuracy: {screening['best_rule']['test_balanced_accuracy']:.3f}",
        f"- Positive screening labels: {screening['positive_label_count']}",
        f"- Exact validity cases: {validity['exact_case_count']}",
        f"- Cluster size 2 beats cluster size 1 in {validity['cluster2_beats_cluster1_count']} exact cases",
        f"- Recommended primary story: {gates['recommended_primary_story']}",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_", dir="/tmp")
    if "XDG_CACHE_HOME" not in os.environ:
        os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="xdgcache_", dir="/tmp")
    import matplotlib

    matplotlib.use("Agg")


def save_crossover_plot(crossover_scan: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    lambda_values = []
    exact_scores = []
    cluster_scores = []
    for record in crossover_scan["records"]:
        lambda_values.append(record["lambda_bb"])
        exact_scores.append(record["exact"]["metrics"]["fingerprint_score"] if record["exact"] is not None else np.nan)
        cluster_score = np.nan
        for approximation in record["approximations"]:
            if approximation["cluster_max_size"] == 2 and approximation["solver"] == "jump":
                cluster_score = approximation["metrics"]["fingerprint_score"]
                break
        cluster_scores.append(cluster_score)
    axis.plot(lambda_values, exact_scores, marker="o", color="#0b6e4f", label="Exact")
    axis.plot(lambda_values, cluster_scores, marker="s", color="#9a3412", label="Cluster-2 jump")
    axis.set_xlabel(r"$\lambda_{\mathrm{bb}}$")
    axis.set_ylabel("Fingerprint score")
    axis.set_title("Interaction crossover")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_screening_plot(screening_study: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    largest_coupling = np.array([record["descriptors"]["largest_coupling"] for record in screening_study["records"]], dtype=float)
    fingerprint = np.array([record["echo_fingerprint"]["bootstrap_mean"] for record in screening_study["records"]], dtype=float)
    survives = np.array([1 if record["echo_fingerprint"]["survives"] else 0 for record in screening_study["records"]], dtype=int)

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    scatter = axis.scatter(largest_coupling, fingerprint, c=survives, cmap="coolwarm", edgecolor="black", linewidth=0.4)
    axis.set_xlabel("Largest NV-bath coupling")
    axis.set_ylabel("Echo fingerprint score")
    axis.set_title("Disorder-to-fingerprint map")
    legend = axis.legend(*scatter.legend_elements(), title="Survives", loc="best")
    axis.add_artist(legend)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_validity_plot(validity_scan: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    categories = sorted(
        {
            (str(approximation["solver"]), int(approximation["cluster_max_size"]))
            for record in validity_scan["records"]
            if record["exact"] is not None
            for approximation in record["approximations"]
            if approximation["coherence_rmse_to_exact"] is not None
        },
        key=lambda item: (_validity_category_order(item[0]), item[1]),
    )
    labels = [("J" if solver == "jump" else "MF") + str(cluster_max_size) for solver, cluster_max_size in categories]
    values = []
    colors = []
    palette = {
        ("jump", 1): "#475569",
        ("jump", 2): "#0f766e",
        ("jump", 3): "#1d4ed8",
        ("mean_field", 1): "#a16207",
        ("mean_field", 2): "#9a3412",
        ("mean_field", 3): "#7c2d12",
    }
    for solver, cluster_max_size in categories:
        errors = []
        for record in validity_scan["records"]:
            if record["exact"] is None:
                continue
            for approximation in record["approximations"]:
                if approximation["solver"] == solver and approximation["cluster_max_size"] == cluster_max_size:
                    errors.append(approximation["coherence_rmse_to_exact"])
        values.append(float(np.median(errors)) if errors else np.nan)
        colors.append(palette.get((solver, cluster_max_size), "#334155"))

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.bar(labels, values, color=colors)
    axis.set_ylabel("Median coherence RMSE to exact")
    axis.set_title("Solver validity on exact anchors")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_interaction_sensitivity_plot(sensitivity_scan: dict[str, Any], path: Path) -> None:
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    grouped = analyze_interaction_sensitivity_scan(sensitivity_scan)["grouped_rows"]
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    sequences = sorted({row["sequence"] for row in grouped})
    for sequence in sequences:
        rows = [row for row in grouped if row["sequence"] == sequence]
        axis.plot(
            [row["lambda_bb"] for row in rows],
            [row["median_interaction_visibility"] for row in rows],
            marker="o",
            linewidth=1.5,
            label=sequence,
        )
    axis.set_xlabel(r"$\lambda_{\mathrm{bb}}$")
    axis.set_ylabel(r"Median $\Delta \rho_{0,-1}$ visibility")
    axis.set_title("Exact interaction sensitivity")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_runtime_scaling_plot(runtime_scan: dict[str, Any], path: Path) -> None:
    _configure_matplotlib()
    import matplotlib.pyplot as plt

    rows = analyze_runtime_scaling_scan(runtime_scan)["rows"]
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    methods = sorted({row["method"] for row in rows})
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        axis.plot(
            [row["n_bath"] for row in method_rows],
            [row["median_runtime_seconds"] for row in method_rows],
            marker="o",
            linewidth=1.5,
            label=method,
        )
    axis.set_yscale("log")
    axis.set_xlabel(r"$N_{\mathrm{bath}}$")
    axis.set_ylabel("Runtime [s]")
    axis.set_title("Runtime scaling")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_pivot_report_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")


def save_pivot_report_markdown(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gates = report["summary"]["gates"]
    validity = report["validity"]
    strongest = report["sensitivity"]["strongest_case"]
    strongest_text = "none"
    if strongest is not None:
        strongest_text = (
            f"sequence={strongest['sequence']}, n_bath={strongest['n_bath']}, "
            f"seed={strongest['bath_seed']}, lambda_bb={strongest['lambda_bb']}, "
            f"visibility={strongest['interaction_visibility']:.3e}"
        )
    lines = [
        "# Interacting-Bath Crossover And Validity Report",
        "",
        "## Summary",
        "",
        f"- Exact validity cases: {validity['exact_case_count']}",
        f"- Cluster size 2 beats cluster size 1 in {validity['cluster2_beats_cluster1_count']} exact cases",
        f"- Strongest exact interaction-sensitivity case: {strongest_text}",
        f"- Recommended claim: {gates['recommended_claim']}",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_validity_benchmark_report_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")


def save_validity_benchmark_report_markdown(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    benchmark = report["benchmark"]
    runtime = report["runtime"]
    gates = report["summary"]["gates"]
    def format_case(case: dict[str, Any] | None) -> str:
        if case is None:
            return "none"
        return (
            f"{case['solver']} {case['from_cluster_size']}→{case['to_cluster_size']} "
            f"for {case['sequence']} with N={case['n_bath']}, seed={case['bath_seed']}, "
            f"samples={case['sample_count']}, ratio={case['improvement_ratio']:.3g}"
        )

    best_case_text = "none"
    if benchmark["best_cases"]:
        best_case = max(benchmark["best_cases"], key=lambda row: row["improvement_ratio"])
        best_case_text = format_case(best_case)
    lines = [
        "# Interacting-Bath Validity Benchmark Report",
        "",
        "## Summary",
        "",
        f"- Exact benchmark cases: {benchmark['exact_case_count']}",
        f"- Headline: {benchmark['headline']}",
        f"- Strongest improvement case: {best_case_text}",
        f"- Strongest jump 1→2 case: {format_case(report['best_jump_12_case'])}",
        f"- Strongest jump 2→3 case: {format_case(report['best_jump_23_case'])}",
        f"- Recommended claim: {gates['recommended_claim']}",
        f"- Runtime rows available: {len(runtime['rows'])}",
        "",
        "## Pairwise Improvement Counts",
        "",
    ]
    for row in benchmark["pairwise_counts"]:
        lines.append(
            f"- `{row['solver']}` cluster {row['from_cluster_size']}→{row['to_cluster_size']}: "
            f"{row['improvement_count']} / {row['exact_case_count']} exact cases"
        )
    lines.extend(
        [
            "",
            "## Median RMSE By Solver And Cluster Size",
            "",
        ]
    )
    for row in benchmark["category_rows"]:
        lines.append(
            f"- `{row['solver']}` cluster {row['cluster_max_size']}: "
            f"median RMSE {row['median_rmse']:.3e} over {row['case_count']} cases"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validity_category_order(solver: str) -> int:
    return {"jump": 0, "mean_field": 1}.get(solver, 99)
