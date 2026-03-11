from __future__ import annotations

import unittest

import numpy as np

from verification.engines import exact_result, run_stochastic_batch, run_trajectory
from verification.metrics import trace_metric
from verification.models import (
    PRODUCT_ORDER_CHI_PSI,
    PRODUCT_ORDER_PSI_CHI,
    build_higher_spin_model,
    build_two_spin_model,
    kron_state,
    matlab_step_count,
    reference_step_count,
)
from verification.operators import pauli_x, pauli_z, spin_matrices
from verification.scenarios import core_scenarios


class VerificationTests(unittest.TestCase):
    def test_pauli_matrices_are_hermitian(self) -> None:
        for matrix in (pauli_x(), pauli_z()):
            self.assertTrue(np.allclose(matrix, matrix.conj().T))

    def test_spin_half_matches_pauli_over_two(self) -> None:
        sx, _, sz = spin_matrices(0.5)
        self.assertTrue(np.allclose(sx, 0.5 * pauli_x()))
        self.assertTrue(np.allclose(sz, 0.5 * pauli_z()))

    def test_product_state_norm_identity(self) -> None:
        psi = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
        chi = np.array([1.0j, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        phi = kron_state(psi, chi, order=PRODUCT_ORDER_PSI_CHI)
        self.assertAlmostEqual(np.linalg.norm(phi), np.linalg.norm(psi) * np.linalg.norm(chi))

    def test_two_spin_hamiltonian_is_hermitian(self) -> None:
        model = build_two_spin_model()
        hamiltonian = model.full_hamiltonian(PRODUCT_ORDER_PSI_CHI)
        self.assertTrue(np.allclose(hamiltonian, hamiltonian.conj().T))

    def test_higher_spin_hamiltonian_is_hermitian(self) -> None:
        model = build_higher_spin_model(2.5)
        hamiltonian = model.full_hamiltonian(PRODUCT_ORDER_PSI_CHI)
        self.assertTrue(np.allclose(hamiltonian, hamiltonian.conj().T))

    def test_exact_propagation_preserves_norm(self) -> None:
        specs = {spec.name: spec for spec in core_scenarios()}
        scenario = specs["test_unitary"].resolve("reference")
        result = exact_result(scenario)
        self.assertAlmostEqual(result.phi_norm, 1.0, places=12)
        self.assertAlmostEqual(trace_metric(result.phi), 1.0, places=12)

    def test_matlab_step_count_includes_extra_endpoint_step(self) -> None:
        self.assertEqual(matlab_step_count(1e-2, 1.0), 101)
        self.assertEqual(reference_step_count(1e-2, 1.0), 100)

    def test_meanfield_faithful_order_matches_archived_script(self) -> None:
        specs = {spec.name: spec for spec in core_scenarios()}
        faithful = specs["simulation_meanfield"].resolve("faithful")
        reference = specs["simulation_meanfield"].resolve("reference")
        self.assertEqual(faithful.product_order, PRODUCT_ORDER_CHI_PSI)
        self.assertEqual(reference.product_order, PRODUCT_ORDER_PSI_CHI)

    def test_trace_metric_equals_norm_squared(self) -> None:
        vector = np.array([1.0, 2.0j, -1.0j], dtype=np.complex128)
        self.assertAlmostEqual(trace_metric(vector), np.linalg.norm(vector) ** 2)

    def test_batch_path_matches_single_trajectory_for_one_sample(self) -> None:
        specs = {spec.name: spec for spec in core_scenarios()}
        for name in ("test_jumps", "simulation_meanfield"):
            scenario = specs[name].resolve("reference")
            rng_single = np.random.default_rng(7)
            single = run_trajectory(scenario, rng_single)

            rng_batch = np.random.default_rng(7)
            psi, chi, phi, phi_norms = run_stochastic_batch(scenario, n_samples=1, rng=rng_batch)

            self.assertTrue(np.allclose(psi[:, 0], single.psi))
            self.assertTrue(np.allclose(chi[:, 0], single.chi))
            self.assertTrue(np.allclose(phi[:, 0], single.phi))
            self.assertAlmostEqual(phi_norms[0], single.phi_norm)


if __name__ == "__main__":
    unittest.main()
