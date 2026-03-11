from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .models import ProductStateBenchmark, build_default_higher_spin_benchmark, build_default_two_spin_benchmark
from .observables import density_trace, interaction_expectation
from .solvers import EnsembleResult, propagate_exact_state, run_jump_ensemble, run_mean_field_ensemble


def _median(values: list[float]) -> float:
    return float(np.median(np.array(values, dtype=float)))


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


def _run_product_state_benchmark_experiment(
    *,
    benchmark: ProductStateBenchmark,
    solver: str,
    sample_sizes: list[int] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    sample_sizes = sample_sizes or [32, 128, 512, 2048]
    seeds = seeds or list(range(8))

    exact_phi = propagate_exact_state(benchmark)
    result: dict[str, Any] = {
        "benchmark": {
            "dt": benchmark.dt,
            "t_max": benchmark.t_max,
            "n_steps": benchmark.n_steps,
        },
        "solver": solver,
        "exact": {
            "phi_norm": float(np.linalg.norm(exact_phi)),
            "phi_trace": density_trace(exact_phi),
            "interaction_expectation": interaction_expectation(exact_phi, benchmark.interaction_hamiltonian),
        },
        "sample_sizes": sample_sizes,
        "seeds": seeds,
        "per_sample_size": [],
    }

    for n_samples in sample_sizes:
        per_seed: list[dict[str, Any]] = []
        ensemble_objects: list[EnsembleResult] = []
        for seed in seeds:
            if solver == "jump":
                ensemble = run_jump_ensemble(benchmark, n_samples=n_samples, seed=seed, exact_phi=exact_phi)
            elif solver == "mean-field":
                ensemble = run_mean_field_ensemble(benchmark, n_samples=n_samples, seed=seed, exact_phi=exact_phi)
            else:
                raise ValueError(f"Unsupported solver: {solver}")
            ensemble_objects.append(ensemble)
            per_seed.append(
                {
                    "seed": seed,
                    "mean_phi_norm": ensemble.mean_phi_norm,
                    "mean_phi_trace": ensemble.mean_phi_trace,
                    "interaction_expectation": ensemble.mean_interaction_expectation,
                    "state_error": ensemble.state_error,
                    "psi_norm_mean": ensemble.psi_norm_mean,
                    "chi_norm_mean": ensemble.chi_norm_mean,
                    "phi_norm_mean": ensemble.phi_norm_mean,
                }
            )

        result["per_sample_size"].append(
            {
                "n_samples": n_samples,
                "per_seed": per_seed,
                "median": {
                    "mean_phi_norm": _median([item.mean_phi_norm for item in ensemble_objects]),
                    "mean_phi_trace": _median([item.mean_phi_trace for item in ensemble_objects]),
                    "interaction_expectation": _median([item.mean_interaction_expectation for item in ensemble_objects]),
                    "state_error": _median([item.state_error for item in ensemble_objects]),
                    "norm_gap": _median([abs(item.mean_phi_norm - 1.0) for item in ensemble_objects]),
                },
            }
        )

    first = result["per_sample_size"][0]["median"]
    last = result["per_sample_size"][-1]["median"]
    error_improvement = float("inf") if last["state_error"] == 0 else first["state_error"] / last["state_error"]
    norm_condition = last["norm_gap"] < 5e-2
    error_condition = error_improvement >= 2.0
    if error_condition and norm_condition:
        label = "Supports convergence"
    elif error_condition or norm_condition:
        label = "Mixed"
    else:
        label = "Does not support convergence"
    result["classification"] = {
        "label": label,
        "error_improvement_factor": error_improvement,
        "largest_sample_norm_gap": last["norm_gap"],
    }
    return result


def run_two_spin_benchmark_experiment(
    *,
    benchmark: ProductStateBenchmark | None = None,
    solver: str = "jump",
    sample_sizes: list[int] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    benchmark = benchmark or build_default_two_spin_benchmark()
    result = _run_product_state_benchmark_experiment(
        benchmark=benchmark,
        solver=solver,
        sample_sizes=sample_sizes,
        seeds=seeds,
    )
    result["benchmark"]["label"] = "two-spin"
    return result


def run_higher_spin_benchmark_experiment(
    *,
    benchmark: ProductStateBenchmark | None = None,
    spin: float = 2.5,
    solver: str = "jump",
    sample_sizes: list[int] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    benchmark = benchmark or build_default_higher_spin_benchmark(spin=spin)
    result = _run_product_state_benchmark_experiment(
        benchmark=benchmark,
        solver=solver,
        sample_sizes=sample_sizes or [16, 64, 256, 1024],
        seeds=seeds or list(range(6)),
    )
    result["benchmark"]["label"] = "higher-spin"
    result["benchmark"]["spin"] = spin
    return result


def run_solver_comparison_experiment(
    *,
    benchmark: ProductStateBenchmark,
    benchmark_label: str,
    sample_sizes: list[int],
    seeds: list[int],
) -> dict[str, Any]:
    jump = _run_product_state_benchmark_experiment(
        benchmark=benchmark,
        solver="jump",
        sample_sizes=sample_sizes,
        seeds=seeds,
    )
    mean_field = _run_product_state_benchmark_experiment(
        benchmark=benchmark,
        solver="mean-field",
        sample_sizes=sample_sizes,
        seeds=seeds,
    )
    comparison = {
        "benchmark": {
            "label": benchmark_label,
            "dt": benchmark.dt,
            "t_max": benchmark.t_max,
            "n_steps": benchmark.n_steps,
        },
        "jump": jump,
        "mean_field": mean_field,
    }
    if "spin" in jump["benchmark"]:
        comparison["benchmark"]["spin"] = jump["benchmark"]["spin"]
    return comparison


def run_two_spin_solver_comparison_experiment(
    *,
    benchmark: ProductStateBenchmark | None = None,
    sample_sizes: list[int] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    benchmark = benchmark or build_default_two_spin_benchmark()
    return run_solver_comparison_experiment(
        benchmark=benchmark,
        benchmark_label="two-spin",
        sample_sizes=sample_sizes or [32, 128, 512, 2048],
        seeds=seeds or list(range(8)),
    )


def run_higher_spin_solver_comparison_experiment(
    *,
    benchmark: ProductStateBenchmark | None = None,
    spin: float = 2.5,
    sample_sizes: list[int] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    benchmark = benchmark or build_default_higher_spin_benchmark(spin=spin)
    comparison = run_solver_comparison_experiment(
        benchmark=benchmark,
        benchmark_label="higher-spin",
        sample_sizes=sample_sizes or [16, 64, 256, 1024],
        seeds=seeds or list(range(6)),
    )
    comparison["benchmark"]["spin"] = spin
    return comparison


def save_experiment_json(result: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8")


def save_convergence_plot(result: dict[str, Any], path: Path) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_", dir="/tmp")
    if "XDG_CACHE_HOME" not in os.environ:
        os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="xdgcache_", dir="/tmp")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_values = [item["n_samples"] for item in result["per_sample_size"]]
    norm_gaps = [item["median"]["norm_gap"] for item in result["per_sample_size"]]
    state_errors = [item["median"]["state_error"] for item in result["per_sample_size"]]

    figure, axis_left = plt.subplots(figsize=(8, 5))
    axis_left.plot(x_values, norm_gaps, marker="o", linewidth=1.8, color="#0b6e4f")
    axis_left.set_xscale("log")
    axis_left.set_yscale("log")
    axis_left.set_xlabel("Number of stochastic samples")
    axis_left.set_ylabel("| ||<Phi>|| - 1 |", color="#0b6e4f")
    axis_left.tick_params(axis="y", labelcolor="#0b6e4f")

    axis_right = axis_left.twinx()
    axis_right.plot(x_values, state_errors, marker="s", linewidth=1.8, color="#9a3412")
    axis_right.set_yscale("log")
    axis_right.set_ylabel("||<Phi> - Phi_exact||", color="#9a3412")
    axis_right.tick_params(axis="y", labelcolor="#9a3412")

    figure.suptitle(f"{result['benchmark'].get('label', 'product-state')} jump benchmark convergence")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_solver_comparison_plot(result: dict[str, Any], path: Path) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_", dir="/tmp")
    if "XDG_CACHE_HOME" not in os.environ:
        os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="xdgcache_", dir="/tmp")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_values = [item["n_samples"] for item in result["jump"]["per_sample_size"]]
    jump_errors = [item["median"]["state_error"] for item in result["jump"]["per_sample_size"]]
    mean_field_errors = [item["median"]["state_error"] for item in result["mean_field"]["per_sample_size"]]
    jump_norms = [item["median"]["norm_gap"] for item in result["jump"]["per_sample_size"]]
    mean_field_norms = [item["median"]["norm_gap"] for item in result["mean_field"]["per_sample_size"]]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(x_values, jump_errors, marker="o", linewidth=1.8, color="#9a3412", label="jump")
    axes[0].plot(x_values, mean_field_errors, marker="s", linewidth=1.8, color="#1d4ed8", label="mean-field")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("State error")
    axes[0].set_xlabel("Number of stochastic samples")
    axes[0].set_ylabel("||<Phi> - Phi_exact||")
    axes[0].legend()

    axes[1].plot(x_values, jump_norms, marker="o", linewidth=1.8, color="#9a3412", label="jump")
    axes[1].plot(x_values, mean_field_norms, marker="s", linewidth=1.8, color="#1d4ed8", label="mean-field")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("Norm gap")
    axes[1].set_xlabel("Number of stochastic samples")
    axes[1].set_ylabel("| ||<Phi>|| - 1 |")
    axes[1].legend()

    figure.suptitle(f"{result['benchmark'].get('label', 'product-state')} solver comparison")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
