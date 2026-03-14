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
    parser.add_argument(
        "--benchmark",
        choices=[
            "two-spin",
            "higher-spin",
            "nv-nitrogen",
            "nv-bath",
            "nv-bath-ramsey-scan",
            "nv-bath-validity-scan",
        ],
        default="two-spin",
    )
    parser.add_argument("--solver", choices=["jump", "mean-field", "mean_field", "compare"], default="jump")
    parser.add_argument("--spin", type=float, default=2.5, help="Spin value for --benchmark higher-spin.")
    parser.add_argument("--sample-sizes", help="Comma-separated sample sizes.")
    parser.add_argument("--seeds", help="Comma-separated RNG seeds.")
    parser.add_argument("--n-samples", type=int, help="Number of stochastic samples for bath scans.")
    parser.add_argument("--jump-samples", type=int, help="Number of jump samples for solver-validity scans.")
    parser.add_argument("--mean-field-samples", type=int, help="Number of mean-field samples for solver-validity scans.")
    parser.add_argument("--n-bath-values", help="Comma-separated bath sizes for disorder scans.")
    parser.add_argument("--bath-seeds", help="Comma-separated geometry seeds for disorder scans.")
    parser.add_argument("--n-bath", type=int, default=10, help="Number of bath spins for nv-bath.")
    parser.add_argument("--r-min", type=float, default=5.0, help="Inner bath radius in Angstrom.")
    parser.add_argument("--r-max", type=float, default=30.0, help="Outer bath radius in Angstrom.")
    parser.add_argument("--b-field", type=float, default=0.0, help="External B_z field in Tesla.")
    parser.add_argument("--dt", type=float, default=1e-2, help="Time step for NV bath simulations.")
    parser.add_argument("--t-max", type=float, default=1.0, help="Total evolution time for NV bath simulations.")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--plot-out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Normalize solver name
    solver = args.solver.replace("-", "_") if args.solver != "compare" else "compare"

    if args.benchmark == "nv-nitrogen":
        from .nv_model import build_nv_nitrogen_model, propagate_nv_exact
        import numpy as np

        json_out = args.json_out or Path("docs/nv-nitrogen-results.json")
        results = {}
        for isotope in [14, 15]:
            model = build_nv_nitrogen_model(isotope, B_z=args.b_field)
            phi = propagate_nv_exact(model)
            eigenvalues = np.sort(np.linalg.eigvalsh(model.hamiltonian)).tolist()
            results[f"N{isotope}"] = {
                "isotope": isotope,
                "hamiltonian_shape": list(model.hamiltonian.shape),
                "eigenvalues": eigenvalues,
                "final_norm": float(np.linalg.norm(phi)),
                "n_steps": model.n_steps,
            }
        result = {"benchmark": "nv-nitrogen", "B_z": args.b_field, "results": results}
        save_experiment_json(result, json_out)
        print(f"NV-nitrogen benchmark")
        for iso in [14, 15]:
            print(f"  N{iso}: norm={results[f'N{iso}']['final_norm']:.12f}, eigenvalues={results[f'N{iso}']['eigenvalues']}")
        print(f"JSON: {json_out}")
        return 0

    if args.benchmark == "nv-bath":
        from .bath_experiments import (
            run_nv_bath_decoherence,
            save_bath_experiment_json,
            save_decoherence_plot,
        )

        solver_name = "jump" if solver == "compare" else solver
        json_out = args.json_out or Path(f"docs/nv-bath-{solver_name}-results.json")
        plot_out = args.plot_out or Path(f"docs/nv-bath-{solver_name}-decoherence.png")
        sample_sizes = _parse_csv_ints(args.sample_sizes) if args.sample_sizes else None
        n_samples = sample_sizes[0] if sample_sizes else 64

        result = run_nv_bath_decoherence(
            args.n_bath,
            args.r_min,
            args.r_max,
            n_samples,
            B_z=args.b_field,
            solver=solver_name,
            dt=args.dt,
            t_max=args.t_max,
        )
        save_bath_experiment_json(result, json_out)
        save_decoherence_plot(result, plot_out)
        print(f"NV-bath benchmark ({solver_name}), {args.n_bath} bath spins")
        print(f"  Mean psi norm: {result['mean_psi_norm']:.6f}")
        print(f"  Final <Sz>: {result['mean_sz'][-1]:.6f}")
        print(f"JSON: {json_out}")
        print(f"Plot: {plot_out}")
        return 0

    if args.benchmark == "nv-bath-ramsey-scan":
        from .bath_experiments import run_ramsey_disorder_scan, save_bath_experiment_json

        n_bath_values = _parse_csv_ints(args.n_bath_values) if args.n_bath_values else [2, 4, 8, 12]
        bath_seeds = _parse_csv_ints(args.bath_seeds) if args.bath_seeds else list(range(8))
        n_samples = args.n_samples or 64
        json_out = args.json_out or Path("docs/nv-bath-ramsey-disorder-scan.json")

        result = run_ramsey_disorder_scan(
            n_bath_values=n_bath_values,
            bath_seeds=bath_seeds,
            n_samples=n_samples,
            r_min=args.r_min,
            r_max=args.r_max,
            B_z=args.b_field,
            dt=args.dt,
            t_max=args.t_max,
        )
        save_bath_experiment_json(result, json_out)
        print("NV-bath Ramsey disorder scan")
        print(f"  Realizations: {len(result['realizations'])}")
        print(f"JSON: {json_out}")
        return 0

    if args.benchmark == "nv-bath-validity-scan":
        from .bath_experiments import run_solver_validity_scan, save_bath_experiment_json

        n_bath_values = _parse_csv_ints(args.n_bath_values) if args.n_bath_values else [1, 2, 4, 8]
        bath_seeds = _parse_csv_ints(args.bath_seeds) if args.bath_seeds else list(range(6))
        jump_samples = args.jump_samples or args.n_samples or 64
        mean_field_samples = args.mean_field_samples or args.n_samples or 64
        json_out = args.json_out or Path("docs/nv-bath-solver-validity-scan.json")

        result = run_solver_validity_scan(
            n_bath_values=n_bath_values,
            bath_seeds=bath_seeds,
            jump_samples=jump_samples,
            mean_field_samples=mean_field_samples,
            r_min=args.r_min,
            r_max=args.r_max,
            B_z=args.b_field,
            dt=args.dt,
            t_max=args.t_max,
        )
        save_bath_experiment_json(result, json_out)
        print("NV-bath solver-validity scan")
        print(f"  Realizations: {len(result['realizations'])}")
        print(f"JSON: {json_out}")
        return 0

    if args.benchmark == "two-spin":
        sample_sizes = _parse_csv_ints(args.sample_sizes) if args.sample_sizes else [32, 128, 512, 2048]
        seeds = _parse_csv_ints(args.seeds) if args.seeds else [0, 1, 2, 3, 4, 5, 6, 7]
        if args.solver == "compare":
            json_out = args.json_out or Path("docs/two-spin-solver-comparison-results.json")
            plot_out = args.plot_out or Path("docs/two-spin-solver-comparison.png")
            result = run_two_spin_solver_comparison_experiment(sample_sizes=sample_sizes, seeds=seeds)
            save_solver_comparison_plot(result, plot_out)
        else:
            suffix = "mean-field" if solver == "mean_field" else "benchmark"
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
            suffix = "mean-field" if solver == "mean_field" else "benchmark"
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
