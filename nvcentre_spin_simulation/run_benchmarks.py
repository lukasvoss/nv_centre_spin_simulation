from __future__ import annotations

import argparse
from pathlib import Path

from .experiments import (
    run_higher_spin_benchmark_experiment,
    run_higher_spin_solver_comparison_experiment,
    run_two_spin_solver_comparison_experiment,
    run_two_spin_benchmark_experiment,
    save_convergence_plot,
    save_experiment_json,
    save_solver_comparison_plot,
)


def _parse_csv_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run clean Python benchmark implementations for the archived spin models.")
    parser.add_argument("--benchmark", choices=["two-spin", "higher-spin"], default="two-spin")
    parser.add_argument("--solver", choices=["jump", "mean-field", "compare"], default="jump")
    parser.add_argument("--spin", type=float, default=2.5, help="Spin value for --benchmark higher-spin.")
    parser.add_argument("--sample-sizes", help="Comma-separated sample sizes.")
    parser.add_argument("--seeds", help="Comma-separated RNG seeds.")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--plot-out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.benchmark == "two-spin":
        sample_sizes = _parse_csv_ints(args.sample_sizes) if args.sample_sizes else [32, 128, 512, 2048]
        seeds = _parse_csv_ints(args.seeds) if args.seeds else [0, 1, 2, 3, 4, 5, 6, 7]
        if args.solver == "compare":
            json_out = args.json_out or Path("docs/two-spin-solver-comparison-results.json")
            plot_out = args.plot_out or Path("docs/two-spin-solver-comparison.png")
            result = run_two_spin_solver_comparison_experiment(sample_sizes=sample_sizes, seeds=seeds)
            save_solver_comparison_plot(result, plot_out)
        else:
            suffix = "mean-field" if args.solver == "mean-field" else "benchmark"
            json_out = args.json_out or Path(f"docs/two-spin-{suffix}-results.json")
            plot_out = args.plot_out or Path(f"docs/two-spin-{suffix}-convergence.png")
            result = run_two_spin_benchmark_experiment(sample_sizes=sample_sizes, seeds=seeds, solver=args.solver)
            save_convergence_plot(result, plot_out)
    else:
        sample_sizes = _parse_csv_ints(args.sample_sizes) if args.sample_sizes else [16, 64, 256, 1024]
        seeds = _parse_csv_ints(args.seeds) if args.seeds else [0, 1, 2, 3, 4, 5]
        if args.solver == "compare":
            json_out = args.json_out or Path("docs/higher-spin-solver-comparison-results.json")
            plot_out = args.plot_out or Path("docs/higher-spin-solver-comparison.png")
            result = run_higher_spin_solver_comparison_experiment(
                spin=args.spin,
                sample_sizes=sample_sizes,
                seeds=seeds,
            )
            save_solver_comparison_plot(result, plot_out)
        else:
            suffix = "mean-field" if args.solver == "mean-field" else "benchmark"
            json_out = args.json_out or Path(f"docs/higher-spin-{suffix}-results.json")
            plot_out = args.plot_out or Path(f"docs/higher-spin-{suffix}-convergence.png")
            result = run_higher_spin_benchmark_experiment(
                spin=args.spin,
                sample_sizes=sample_sizes,
                seeds=seeds,
                solver=args.solver,
            )
            save_convergence_plot(result, plot_out)

    save_experiment_json(result, json_out)

    print(f"{args.benchmark} benchmark implementation ({args.solver})")
    if args.solver == "compare":
        print(f"Jump classification: {result['jump']['classification']['label']}")
        print(f"Mean-field classification: {result['mean_field']['classification']['label']}")
    else:
        print(f"Classification: {result['classification']['label']}")
    print(f"JSON: {json_out}")
    print(f"Plot: {plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
