"""Paper-focused analysis for disorder-aware NV bath screening."""

from __future__ import annotations

import argparse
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


def compute_ramsey_metrics(
    times: np.ndarray,
    coherence: np.ndarray,
    mean_sz: np.ndarray,
) -> dict[str, float]:
    """Extract short-time Ramsey metrics from a coherence time series."""
    if times.ndim != 1 or coherence.ndim != 1 or mean_sz.ndim != 1:
        raise ValueError("times, coherence, and mean_sz must be one-dimensional arrays.")
    if not (len(times) == len(coherence) == len(mean_sz)):
        raise ValueError("times, coherence, and mean_sz must have the same length.")

    n_points = len(times)
    early_window = max(3, min(n_points, 1 + max(1, (n_points - 1) // 5)))
    slope = np.polyfit(times[:early_window], coherence[:early_window], 1)[0] if n_points >= 3 else 0.0
    argmin = int(np.argmin(coherence))
    revival_tail = coherence[argmin:]
    revival_amplitude = float(np.max(revival_tail) - coherence[argmin]) if revival_tail.size > 1 else 0.0
    backflow_score = float(np.sum(np.clip(np.diff(coherence), 0.0, None)))
    sz_drift = float(np.max(mean_sz) - np.min(mean_sz))

    return {
        "initial_coherence": float(coherence[0]),
        "final_coherence": float(coherence[-1]),
        "minimum_coherence": float(np.min(coherence)),
        "coherence_floor": float(np.min(coherence)),
        "coherence_drop": float(coherence[0] - coherence[-1]),
        "floor_drop": float(coherence[0] - np.min(coherence)),
        "revival_amplitude": revival_amplitude,
        "early_decay_rate": float(max(0.0, -slope)),
        "backflow_score": backflow_score,
        "sz_drift": sz_drift,
    }


def _get_metric_array(realizations: list[dict[str, Any]], field_path: tuple[str, str]) -> np.ndarray:
    outer, inner = field_path
    values = []
    for record in realizations:
        value = record[outer][inner]
        values.append(np.nan if value is None else float(value))
    return np.array(values, dtype=float)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    positives = y_true == 1
    negatives = y_true == 0
    tpr = float(np.mean(y_pred[positives] == 1)) if np.any(positives) else 0.0
    tnr = float(np.mean(y_pred[negatives] == 0)) if np.any(negatives) else 0.0
    return 0.5 * (tpr + tnr)


def analyze_disorder_correlations(ramsey_scan: dict[str, Any]) -> dict[str, Any]:
    """Correlation table between disorder descriptors and Ramsey metrics."""
    realizations = ramsey_scan["realizations"]
    descriptor_keys = [
        "largest_coupling",
        "concentration_ratio",
        "nearest_neighbor_gap",
        "top3_weight",
        "min_distance",
        "mean_distance",
    ]
    metric_keys = [
        "coherence_drop",
        "floor_drop",
        "early_decay_rate",
        "revival_amplitude",
        "backflow_score",
        "final_coherence",
        "coherence_floor",
    ]

    rows: list[dict[str, Any]] = []
    strongest: dict[str, Any] | None = None
    for descriptor in descriptor_keys:
        x = _get_metric_array(realizations, ("coupling_descriptors", descriptor))
        finite_mask_x = np.isfinite(x)
        for metric in metric_keys:
            y = _get_metric_array(realizations, ("ramsey_metrics", metric))
            mask = finite_mask_x & np.isfinite(y)
            if np.count_nonzero(mask) < 3:
                continue
            correlation, pvalue = spearmanr(x[mask], y[mask])
            row = {
                "descriptor": descriptor,
                "metric": metric,
                "spearman_r": float(correlation),
                "pvalue": float(pvalue),
                "n": int(np.count_nonzero(mask)),
            }
            rows.append(row)
            if strongest is None or abs(row["spearman_r"]) > abs(strongest["spearman_r"]):
                strongest = row

    rows.sort(key=lambda item: abs(item["spearman_r"]), reverse=True)
    return {
        "rows": rows,
        "strongest_pair": strongest,
    }


def derive_screening_rule(ramsey_scan: dict[str, Any]) -> dict[str, Any]:
    """Derive a simple one-feature screening rule for few-spin-dominated baths."""
    realizations = ramsey_scan["realizations"]
    concentration = _get_metric_array(realizations, ("coupling_descriptors", "concentration_ratio"))
    target_threshold = float(np.quantile(concentration, 0.75))
    target = (concentration >= target_threshold).astype(int)

    candidate_metrics = [
        "coherence_drop",
        "floor_drop",
        "final_coherence",
        "coherence_floor",
        "early_decay_rate",
        "revival_amplitude",
        "backflow_score",
    ]
    best_rule: dict[str, Any] | None = None

    for metric in candidate_metrics:
        values = _get_metric_array(realizations, ("ramsey_metrics", metric))
        finite_mask = np.isfinite(values)
        if np.count_nonzero(finite_mask) < 4:
            continue
        if np.ptp(values[finite_mask]) < 1e-4:
            continue

        thresholds = np.unique(np.quantile(values[finite_mask], np.linspace(0.2, 0.8, 13)))
        for direction in ("ge", "le"):
            for threshold in thresholds:
                if direction == "ge":
                    prediction = (values >= threshold).astype(int)
                else:
                    prediction = (values <= threshold).astype(int)
                score = _balanced_accuracy(target[finite_mask], prediction[finite_mask])
                rule = {
                    "target_descriptor": "concentration_ratio",
                    "target_quantile": 0.75,
                    "target_threshold": target_threshold,
                    "metric": metric,
                    "direction": direction,
                    "threshold": float(threshold),
                    "balanced_accuracy": score,
                }
                if best_rule is None or rule["balanced_accuracy"] > best_rule["balanced_accuracy"]:
                    best_rule = rule

    return best_rule or {
        "target_descriptor": "concentration_ratio",
        "target_quantile": 0.75,
        "target_threshold": target_threshold,
        "metric": None,
        "direction": None,
        "threshold": None,
        "balanced_accuracy": 0.0,
    }


def analyze_solver_validity(validity_scan: dict[str, Any]) -> dict[str, Any]:
    """Summarize where mean-field agrees with the jump solver and exact anchors."""
    realizations = validity_scan["realizations"]
    concentration = _get_metric_array(realizations, ("coupling_descriptors", "concentration_ratio"))
    solver_gap = _get_metric_array(realizations, ("comparison", "coherence_rmse"))
    finite_mask = np.isfinite(concentration) & np.isfinite(solver_gap)

    correlation, pvalue = spearmanr(concentration[finite_mask], solver_gap[finite_mask])
    q25, q75 = np.quantile(concentration[finite_mask], [0.25, 0.75])
    weak_mask = finite_mask & (concentration <= q25)
    strong_mask = finite_mask & (concentration >= q75)

    exact_records = [record for record in realizations if record["exact"] is not None]
    jump_better_count = 0
    mean_field_better_count = 0
    for record in exact_records:
        jump_error = float(record["exact"]["jump_coherence_rmse"])
        mean_field_error = float(record["exact"]["mean_field_coherence_rmse"])
        if jump_error < mean_field_error:
            jump_better_count += 1
        elif mean_field_error < jump_error:
            mean_field_better_count += 1

    return {
        "spearman_concentration_vs_gap": float(correlation),
        "pvalue": float(pvalue),
        "weak_regime_threshold": float(q25),
        "strong_regime_threshold": float(q75),
        "weak_regime_median_gap": float(np.median(solver_gap[weak_mask])) if np.any(weak_mask) else None,
        "strong_regime_median_gap": float(np.median(solver_gap[strong_mask])) if np.any(strong_mask) else None,
        "exact_anchor_count": len(exact_records),
        "jump_better_count": jump_better_count,
        "mean_field_better_count": mean_field_better_count,
    }


def build_paper_report(
    ramsey_scan: dict[str, Any],
    validity_scan: dict[str, Any],
) -> dict[str, Any]:
    """Combine scan results into a paper-facing summary object."""
    correlations = analyze_disorder_correlations(ramsey_scan)
    screening_rule = derive_screening_rule(ramsey_scan)
    validity = analyze_solver_validity(validity_scan)

    return {
        "title": "Disorder-aware NV bath screening report",
        "summary": {
            "n_ramsey_realizations": len(ramsey_scan["realizations"]),
            "n_validity_realizations": len(validity_scan["realizations"]),
            "strongest_correlation": correlations["strongest_pair"],
            "screening_rule": screening_rule,
            "solver_validity": validity,
        },
        "correlations": correlations,
        "screening_rule": screening_rule,
        "solver_validity": validity,
    }


def save_paper_report_json(report: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")


def save_paper_report_markdown(report: dict[str, Any], path: Path) -> None:
    strongest = report["summary"]["strongest_correlation"]
    screening = report["screening_rule"]
    validity = report["solver_validity"]

    lines = [
        "# Disorder-Aware NV Bath Screening Report",
        "",
        "## Summary",
        "",
        f"- Ramsey realizations: {report['summary']['n_ramsey_realizations']}",
        f"- Solver-validity realizations: {report['summary']['n_validity_realizations']}",
    ]
    if strongest is not None:
        lines.extend(
            [
                f"- Strongest monotonic relation: `{strongest['descriptor']}` vs `{strongest['metric']}` "
                f"(Spearman `{strongest['spearman_r']:.3f}`, `p = {strongest['pvalue']:.3g}`).",
            ]
        )
    if screening["metric"] is not None:
        direction_text = ">=" if screening["direction"] == "ge" else "<="
        lines.extend(
            [
                f"- Best one-feature screening rule: classify a bath as few-spin-dominated when "
                f"`{screening['metric']}` {direction_text} `{screening['threshold']:.4g}`.",
                f"- Screening balanced accuracy against the top-quartile concentration-ratio target: "
                f"`{screening['balanced_accuracy']:.3f}`.",
            ]
        )
    lines.extend(
        [
            f"- Jump/mean-field disagreement correlates with concentration ratio "
            f"(Spearman `{validity['spearman_concentration_vs_gap']:.3f}`, `p = {validity['pvalue']:.3g}`).",
            f"- Weak-regime median jump/mean-field coherence RMSE: `{validity['weak_regime_median_gap']}`.",
            f"- Strong-regime median jump/mean-field coherence RMSE: `{validity['strong_regime_median_gap']}`.",
            f"- Exact small-bath anchors where jump beats mean-field: "
            f"`{validity['jump_better_count']}/{validity['exact_anchor_count']}`.",
            "",
            "## Notes",
            "",
            "- This report only supports claims inside the independent-bath approximation used by the current code.",
            "- Long-time spectral diffusion and full bath-bath dipolar physics remain out of scope for this model.",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _prepare_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_", dir="/tmp")
    if "XDG_CACHE_HOME" not in os.environ:
        os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="xdgcache_", dir="/tmp")


def save_screening_plot(ramsey_scan: dict[str, Any], path: Path) -> None:
    _prepare_matplotlib()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    realizations = ramsey_scan["realizations"]
    concentration = _get_metric_array(realizations, ("coupling_descriptors", "concentration_ratio"))
    revival = _get_metric_array(realizations, ("ramsey_metrics", "revival_amplitude"))
    floor_drop = _get_metric_array(realizations, ("ramsey_metrics", "floor_drop"))
    n_bath = np.array([record["n_bath"] for record in realizations], dtype=float)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    scatter0 = axes[0].scatter(concentration, floor_drop, c=n_bath, cmap="viridis", s=28, alpha=0.8)
    axes[0].set_xlabel("Concentration ratio g1 / sum g")
    axes[0].set_ylabel("Coherence floor drop")
    axes[0].set_title("Few-spin dominance vs coherence loss")

    scatter1 = axes[1].scatter(concentration, revival, c=n_bath, cmap="viridis", s=28, alpha=0.8)
    axes[1].set_xlabel("Concentration ratio g1 / sum g")
    axes[1].set_ylabel("Revival amplitude")
    axes[1].set_title("Few-spin dominance vs revival")

    colorbar = figure.colorbar(scatter1, ax=axes.tolist(), shrink=0.92)
    colorbar.set_label("Number of bath spins")
    figure.suptitle("Disorder-aware Ramsey screening observables")
    figure.subplots_adjust(top=0.82, wspace=0.32)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_solver_validity_plot(validity_scan: dict[str, Any], path: Path) -> None:
    _prepare_matplotlib()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    realizations = validity_scan["realizations"]
    concentration = _get_metric_array(realizations, ("coupling_descriptors", "concentration_ratio"))
    gap = _get_metric_array(realizations, ("comparison", "coherence_rmse"))

    exact_records = [record for record in realizations if record["exact"] is not None]
    jump_exact = np.array([record["exact"]["jump_coherence_rmse"] for record in exact_records], dtype=float)
    mean_field_exact = np.array([record["exact"]["mean_field_coherence_rmse"] for record in exact_records], dtype=float)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(concentration, gap, s=28, alpha=0.8, color="#0b6e4f")
    axes[0].set_xlabel("Concentration ratio g1 / sum g")
    axes[0].set_ylabel("Jump vs mean-field coherence RMSE")
    axes[0].set_title("Solver-validity regime map")

    if exact_records:
        axes[1].scatter(jump_exact, mean_field_exact, s=35, alpha=0.85, color="#9a3412")
        limit = max(np.max(jump_exact), np.max(mean_field_exact)) * 1.05
        axes[1].plot([0.0, limit], [0.0, limit], linestyle="--", linewidth=1.0, color="#4b5563")
        axes[1].set_xlim(0.0, limit)
        axes[1].set_ylim(0.0, limit)
    axes[1].set_xlabel("Jump vs exact coherence RMSE")
    axes[1].set_ylabel("Mean-field vs exact coherence RMSE")
    axes[1].set_title("Exact small-bath anchors")

    figure.suptitle("Breuer jump vs mean-field validity diagnostics")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a paper-facing NV bath screening report from JSON scan outputs.")
    parser.add_argument("--ramsey-json", type=Path, required=True)
    parser.add_argument("--validity-json", type=Path, required=True)
    parser.add_argument("--report-json-out", type=Path)
    parser.add_argument("--report-md-out", type=Path)
    parser.add_argument("--screening-plot-out", type=Path)
    parser.add_argument("--validity-plot-out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ramsey_scan = json.loads(args.ramsey_json.read_text(encoding="utf-8"))
    validity_scan = json.loads(args.validity_json.read_text(encoding="utf-8"))
    report = build_paper_report(ramsey_scan, validity_scan)

    if args.report_json_out is not None:
        save_paper_report_json(report, args.report_json_out)
    if args.report_md_out is not None:
        save_paper_report_markdown(report, args.report_md_out)
    if args.screening_plot_out is not None:
        save_screening_plot(ramsey_scan, args.screening_plot_out)
    if args.validity_plot_out is not None:
        save_solver_validity_plot(validity_scan, args.validity_plot_out)

    print("Generated disorder-aware NV bath screening report")
    if args.report_md_out is not None:
        print(f"Markdown: {args.report_md_out}")
    if args.report_json_out is not None:
        print(f"JSON: {args.report_json_out}")
    if args.screening_plot_out is not None:
        print(f"Screening plot: {args.screening_plot_out}")
    if args.validity_plot_out is not None:
        print(f"Validity plot: {args.validity_plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
