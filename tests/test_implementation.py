from __future__ import annotations

import unittest

import numpy as np

from nvcentre_spin_simulation.experiments import (
    run_higher_spin_benchmark_experiment,
    run_higher_spin_solver_comparison_experiment,
    run_two_spin_benchmark_experiment,
    run_two_spin_solver_comparison_experiment,
)
from nvcentre_spin_simulation.models import build_default_higher_spin_benchmark, build_default_two_spin_benchmark
from nvcentre_spin_simulation.observables import density_trace
from nvcentre_spin_simulation.solvers import (
    propagate_exact_state,
    run_jump_ensemble,
    run_jump_trajectory,
    run_mean_field_ensemble,
    run_mean_field_trajectory,
)


class ImplementationTests(unittest.TestCase):
    def test_exact_benchmark_preserves_norm(self) -> None:
        benchmark = build_default_two_spin_benchmark()
        phi = propagate_exact_state(benchmark)
        self.assertAlmostEqual(np.linalg.norm(phi), 1.0, places=12)
        self.assertAlmostEqual(density_trace(phi), 1.0, places=12)

    def test_jump_trajectory_product_norm_identity(self) -> None:
        benchmark = build_default_two_spin_benchmark()
        trajectory = run_jump_trajectory(benchmark, np.random.default_rng(3))
        self.assertAlmostEqual(trajectory.phi_norm, trajectory.psi_norm * trajectory.chi_norm, places=12)

    def test_jump_ensemble_tracks_exact_state_reasonably(self) -> None:
        benchmark = build_default_two_spin_benchmark()
        exact_phi = propagate_exact_state(benchmark)
        ensemble = run_jump_ensemble(benchmark, n_samples=512, seed=0, exact_phi=exact_phi)
        self.assertLess(abs(ensemble.mean_phi_norm - 1.0), 6e-2)
        self.assertLess(ensemble.state_error, 0.1)

    def test_experiment_reports_convergence(self) -> None:
        result = run_two_spin_benchmark_experiment(sample_sizes=[32, 128, 512], seeds=[0, 1, 2, 3])
        self.assertEqual(result["classification"]["label"], "Supports convergence")
        self.assertGreater(result["classification"]["error_improvement_factor"], 2.0)

    def test_higher_spin_exact_benchmark_preserves_norm(self) -> None:
        benchmark = build_default_higher_spin_benchmark()
        phi = propagate_exact_state(benchmark)
        self.assertAlmostEqual(np.linalg.norm(phi), 1.0, places=12)
        self.assertAlmostEqual(density_trace(phi), 1.0, places=12)

    def test_higher_spin_experiment_reports_convergence(self) -> None:
        result = run_higher_spin_benchmark_experiment(sample_sizes=[16, 64, 256], seeds=[0, 1, 2, 3])
        self.assertEqual(result["classification"]["label"], "Supports convergence")
        self.assertGreater(result["classification"]["error_improvement_factor"], 2.0)

    def test_mean_field_trajectory_product_norm_identity(self) -> None:
        benchmark = build_default_two_spin_benchmark()
        trajectory = run_mean_field_trajectory(benchmark, np.random.default_rng(3))
        self.assertAlmostEqual(trajectory.phi_norm, trajectory.psi_norm * trajectory.chi_norm, places=12)

    def test_two_spin_mean_field_norm_gap_stays_small(self) -> None:
        benchmark = build_default_two_spin_benchmark()
        exact_phi = propagate_exact_state(benchmark)
        ensemble = run_mean_field_ensemble(benchmark, n_samples=512, seed=0, exact_phi=exact_phi)
        self.assertLess(abs(ensemble.mean_phi_norm - 1.0), 5e-2)

    def test_two_spin_solver_comparison_reports_mixed_or_better_mean_field(self) -> None:
        result = run_two_spin_solver_comparison_experiment(sample_sizes=[32, 128, 512], seeds=[0, 1, 2, 3])
        self.assertEqual(result["jump"]["classification"]["label"], "Supports convergence")
        self.assertIn(result["mean_field"]["classification"]["label"], {"Mixed", "Supports convergence"})

    def test_higher_spin_mean_field_reports_convergence(self) -> None:
        result = run_higher_spin_benchmark_experiment(
            solver="mean-field",
            sample_sizes=[16, 64, 256],
            seeds=[0, 1, 2, 3],
        )
        self.assertEqual(result["classification"]["label"], "Supports convergence")

    def test_higher_spin_solver_comparison_reports_convergence_for_both(self) -> None:
        result = run_higher_spin_solver_comparison_experiment(sample_sizes=[16, 64, 256], seeds=[0, 1, 2, 3])
        self.assertEqual(result["jump"]["classification"]["label"], "Supports convergence")
        self.assertEqual(result["mean_field"]["classification"]["label"], "Supports convergence")


if __name__ == "__main__":
    unittest.main()
