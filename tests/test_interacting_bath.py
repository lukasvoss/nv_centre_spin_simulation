from __future__ import annotations

import unittest

import numpy as np

from nvcentre_spin_simulation.cluster_partition import build_cluster_partition
from nvcentre_spin_simulation.clustered_breuer import run_clustered_breuer_ensemble
from nvcentre_spin_simulation.interacting_bath_model import build_interacting_bath_model
from nvcentre_spin_simulation.interacting_exact import propagate_exact_interacting_observables
from nvcentre_spin_simulation.interacting_experiments import (
    run_cluster_solver_validity_scan,
    run_crossover_phase_scan,
    run_echo_fingerprint_screening_study,
)


class InteractingBathTests(unittest.TestCase):

    def test_cluster_partition_is_deterministic(self) -> None:
        weights = np.array(
            [
                [0.0, 5.0, 1.0, 0.5],
                [5.0, 0.0, 0.2, 0.1],
                [1.0, 0.2, 0.0, 4.0],
                [0.5, 0.1, 4.0, 0.0],
            ],
            dtype=float,
        )
        partition = build_cluster_partition(weights, cluster_max_size=2)
        self.assertEqual(partition.clusters, ((0, 1), (2, 3)))
        self.assertEqual(partition.cluster_of_spin, (0, 0, 1, 1))

    def test_exact_interacting_ramsey_and_hahn_preserve_norm(self) -> None:
        ramsey_model = build_interacting_bath_model(
            2,
            5.0,
            5.2,
            seed=1,
            cluster_max_size=2,
            lambda_bb=5.0,
            sequence="ramsey",
            dt=0.02,
            t_max=0.2,
        )
        hahn_model = build_interacting_bath_model(
            2,
            5.0,
            5.2,
            seed=1,
            cluster_max_size=2,
            lambda_bb=5.0,
            sequence="hahn",
            dt=0.02,
            t_max=0.2,
        )

        ramsey = propagate_exact_interacting_observables(ramsey_model)
        hahn = propagate_exact_interacting_observables(hahn_model)

        self.assertAlmostEqual(ramsey.final_state_norm, 1.0, places=10)
        self.assertAlmostEqual(hahn.final_state_norm, 1.0, places=10)
        self.assertEqual(hahn_model.pulse_sequence.pulse_steps, (5,))
        self.assertEqual(len(ramsey.times), ramsey_model.n_steps + 1)
        self.assertEqual(len(hahn.times), hahn_model.n_steps + 1)

    def test_parallel_clustered_ensemble_is_reproducible(self) -> None:
        model = build_interacting_bath_model(
            3,
            4.5,
            5.0,
            seed=2,
            cluster_max_size=2,
            lambda_bb=20.0,
            sequence="hahn",
            dt=0.05,
            t_max=0.2,
        )
        serial = run_clustered_breuer_ensemble(model, n_samples=6, seed=123, solver="jump", workers=1)
        parallel = run_clustered_breuer_ensemble(model, n_samples=6, seed=123, solver="jump", workers=2)

        self.assertTrue(np.allclose(serial.mean_sx, parallel.mean_sx))
        self.assertTrue(np.allclose(serial.mean_sy, parallel.mean_sy))
        self.assertTrue(np.allclose(serial.mean_sz, parallel.mean_sz))
        self.assertTrue(np.allclose(serial.mean_rho_0m1, parallel.mean_rho_0m1))

    def test_cluster_size_two_beats_one_on_exact_anchor(self) -> None:
        result = run_cluster_solver_validity_scan(
            n_bath_values=[4],
            bath_seeds=[0],
            sequences=["hahn"],
            sample_counts=[32],
            r_min=2.0,
            r_max=2.05,
            lambda_bb=100.0,
            t_max=1.0,
            dt=0.02,
            workers=1,
            freq_unit_hz=1e9,
        )
        record = result["records"][0]
        errors = {
            (approximation["solver"], approximation["cluster_max_size"]): approximation["coherence_rmse_to_exact"]
            for approximation in record["approximations"]
        }
        self.assertLess(errors[("jump", 2)], 1e-3 * errors[("jump", 1)])

    def test_interacting_study_runners_return_expected_shapes(self) -> None:
        crossover = run_crossover_phase_scan(
            n_bath=2,
            bath_seeds=[0],
            lambda_values=[0.0, 1.0],
            sequences=["ramsey"],
            r_min=5.0,
            r_max=6.0,
            jump_samples=2,
            mean_field_samples=2,
            t_max=0.1,
            dt=0.05,
        )
        screening = run_echo_fingerprint_screening_study(
            n_bath_values=[2],
            bath_seeds=[0, 1],
            r_min=5.0,
            r_max=6.0,
            ramsey_samples=2,
            echo_samples=2,
            bootstrap_replicates=2,
            bootstrap_samples=2,
            t_max_ramsey=0.1,
            t_max_echo=0.2,
            dt=0.05,
        )

        self.assertEqual(crossover["study"], "interaction-crossover-phase-scan")
        self.assertEqual(len(crossover["records"]), 2)
        self.assertIn("approximations", crossover["records"][0])
        self.assertEqual(screening["study"], "echo-fingerprint-screening-study")
        self.assertEqual(len(screening["records"]), 2)
        self.assertIn("ramsey", screening["records"][0])
        self.assertIn("echo_fingerprint", screening["records"][0])


if __name__ == "__main__":
    unittest.main()

