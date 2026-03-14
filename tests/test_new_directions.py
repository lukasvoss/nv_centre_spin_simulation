"""Tests for the three new research directions."""

from __future__ import annotations

import unittest

import numpy as np

from nvcentre_spin_simulation.nonequilibrium_analysis import (
    analyze_disorder_averaged_coherence,
    analyze_pulse_sequence_drift,
    fit_stretched_exponential,
    save_disorder_coherence_exponent_plot,
    save_entanglement_vs_cycle_plot,
    save_sequence_drift_plot,
)
from nvcentre_spin_simulation.nonequilibrium_bath_model import (
    MeasurementProtocol,
    ResetProtocol,
    build_nonequilibrium_bath_model,
)
from nvcentre_spin_simulation.nonequilibrium_cycles import (
    _partial_transpose_negativity,
    _two_spin_reduced_density,
    run_clustered_breuer_cycle_ensemble,
    run_exact_nonequilibrium_cycles,
)
from nvcentre_spin_simulation.nonequilibrium_experiments import (
    run_disorder_averaged_coherence_scan,
    run_metastability_scan,
    run_pulse_sequence_drift_scan,
)


class TestEntanglementWitness(unittest.TestCase):
    """Direction 2: Bath entanglement witness tests."""

    def test_negativity_of_product_state_is_zero(self) -> None:
        """Product state |00> has zero entanglement."""
        state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        rho = np.outer(state, state.conj())
        neg = _partial_transpose_negativity(rho)
        self.assertAlmostEqual(neg, 0.0, places=10)

    def test_negativity_of_bell_state_is_half(self) -> None:
        """Bell state (|00> + |11>)/sqrt(2) has negativity 0.5."""
        state = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        rho = np.outer(state, state.conj())
        neg = _partial_transpose_negativity(rho)
        self.assertAlmostEqual(neg, 0.5, places=10)

    def test_two_spin_reduced_density_traces_to_one(self) -> None:
        """Partial trace of a normalized 3-qubit state gives a valid density matrix."""
        rng = np.random.default_rng(42)
        state = rng.standard_normal(8) + 1j * rng.standard_normal(8)
        state = state / np.linalg.norm(state)
        rho = _two_spin_reduced_density(state, 0, 2, 3)
        self.assertAlmostEqual(float(np.real(np.trace(rho))), 1.0, places=10)
        eigenvalues = np.linalg.eigvalsh(rho)
        self.assertTrue(np.all(eigenvalues > -1e-10))

    def test_two_spin_reduced_density_product_state(self) -> None:
        """For a product state |010>, tracing out spin 1 gives |0><0| x |0><0|."""
        state = np.zeros(8, dtype=np.complex128)
        state[2] = 1.0  # |010>
        rho_02 = _two_spin_reduced_density(state, 0, 2, 3)
        expected = np.zeros((4, 4), dtype=np.complex128)
        expected[0, 0] = 1.0  # |00><00| since spin 0 = |0>, spin 2 = |0>
        np.testing.assert_allclose(rho_02, expected, atol=1e-12)

    def test_entanglement_tracked_in_exact_cycles(self) -> None:
        """Exact nonequilibrium cycles include entanglement negativity."""
        model = build_nonequilibrium_bath_model(
            2, 5.0, 5.1,
            seed=1, dt=0.05, t_max=0.2,
            lambda_bb=5.0, cluster_max_size=2,
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0"
            ),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        exact = run_exact_nonequilibrium_cycles(model, n_cycles=3, max_n_bath=4)
        self.assertEqual(len(exact.post_cycle_bath_entanglement_negativity), 3)
        self.assertTrue(np.all(np.isfinite(exact.post_cycle_bath_entanglement_negativity)))

    def test_entanglement_tracked_in_ensemble_cycles(self) -> None:
        """Clustered Breuer ensemble includes entanglement negativity."""
        model = build_nonequilibrium_bath_model(
            2, 5.0, 5.1,
            seed=1, dt=0.05, t_max=0.2,
            lambda_bb=5.0, cluster_max_size=2,
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0"
            ),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        ensemble = run_clustered_breuer_cycle_ensemble(
            model, n_cycles=3, n_samples=4, seed=42, solver="jump"
        )
        self.assertEqual(len(ensemble.post_cycle_bath_entanglement_negativity), 3)
        self.assertTrue(np.all(np.isfinite(ensemble.post_cycle_bath_entanglement_negativity)))


class TestPulseSequenceDrift(unittest.TestCase):
    """Direction 1: Pulse-sequence dependence tests."""

    def test_pulse_sequence_drift_scan_runs(self) -> None:
        scan = run_pulse_sequence_drift_scan(
            n_bath_values=[1],
            bath_seeds=[0],
            sequences=["ramsey", "hahn"],
            lambda_values=[1.0],
            reset_probabilities=[1.0],
            n_cycles=3,
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.1,
            sample_count=4,
            cluster_max_size=1,
            solver="jump",
            exact_n_bath_max=4,
        )
        self.assertEqual(scan["study"], "nonequilibrium-pulse-sequence-drift-scan")
        self.assertEqual(len(scan["records"]), 1)
        self.assertEqual(len(scan["records"][0]["sequence_results"]), 2)
        for seq_result in scan["records"][0]["sequence_results"]:
            self.assertIn("post_cycle_bath_entanglement_negativity", seq_result)

    def test_analyze_pulse_sequence_drift(self) -> None:
        scan = run_pulse_sequence_drift_scan(
            n_bath_values=[1],
            bath_seeds=[0],
            sequences=["ramsey", "hahn"],
            lambda_values=[1.0],
            reset_probabilities=[1.0],
            n_cycles=3,
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.1,
            sample_count=4,
            cluster_max_size=1,
            solver="jump",
            exact_n_bath_max=4,
        )
        analysis = analyze_pulse_sequence_drift(scan)
        self.assertIn("sequence_summary", analysis)
        self.assertIn("ramsey", analysis["sequence_summary"])
        self.assertIn("hahn", analysis["sequence_summary"])


class TestStretchedExponential(unittest.TestCase):
    """Direction 3: Disorder-averaged coherence decay exponent tests."""

    def test_fit_on_synthetic_data(self) -> None:
        """Fit should recover known T2 and n from synthetic stretched-exponential data."""
        t = np.linspace(0.0, 5.0, 200)
        t2_true, n_true = 2.0, 3.0
        coherence = np.exp(-(t / t2_true) ** n_true)
        fit = fit_stretched_exponential(t, coherence)
        self.assertAlmostEqual(fit["T2"], t2_true, places=1)
        self.assertAlmostEqual(fit["n"], n_true, places=1)
        self.assertGreater(fit["r_squared"], 0.99)

    def test_fit_on_gaussian_decay(self) -> None:
        """Gaussian decay should give n close to 2."""
        t = np.linspace(0.0, 3.0, 150)
        coherence = np.exp(-(t / 1.0) ** 2)
        fit = fit_stretched_exponential(t, coherence)
        self.assertAlmostEqual(fit["n"], 2.0, places=0)

    def test_disorder_averaged_coherence_scan_runs(self) -> None:
        scan = run_disorder_averaged_coherence_scan(
            n_bath_values=[1],
            bath_seeds=[0, 1],
            lambda_values=[0.0, 1.0],
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.5,
            sequence="ramsey",
            cluster_sizes=[1],
            exact_n_bath_max=4,
        )
        self.assertEqual(scan["study"], "nonequilibrium-disorder-averaged-coherence-scan")
        self.assertEqual(len(scan["records"]), 4)  # 2 seeds x 2 lambdas

    def test_analyze_disorder_averaged_coherence(self) -> None:
        scan = run_disorder_averaged_coherence_scan(
            n_bath_values=[1],
            bath_seeds=[0, 1],
            lambda_values=[0.0, 1.0],
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.5,
            sequence="ramsey",
            cluster_sizes=[1],
            exact_n_bath_max=4,
        )
        analysis = analyze_disorder_averaged_coherence(scan)
        self.assertIn("fit_rows", analysis)
        self.assertGreater(len(analysis["fit_rows"]), 0)
        for row in analysis["fit_rows"]:
            self.assertIn("n_exponent", row)
            self.assertIn("T2", row)


class TestEntanglementInMetastabilityScan(unittest.TestCase):
    """Verify entanglement data flows through existing metastability scan."""

    def test_metastability_scan_includes_entanglement(self) -> None:
        scan = run_metastability_scan(
            n_bath_values=[2],
            bath_seeds=[0],
            sequences=["ramsey"],
            lambda_values=[1.0],
            reset_probabilities=[1.0],
            n_cycles=2,
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.1,
            sample_count=4,
            cluster_sizes=[2],
            solvers=["jump"],
            workers=1,
            exact_n_bath_max=4,
        )
        record = scan["records"][0]
        approx = record["approximations"][0]
        self.assertIn("post_cycle_bath_entanglement_negativity", approx)
        exact = record["exact"]
        self.assertIn("post_cycle_bath_entanglement_negativity", exact)


if __name__ == "__main__":
    unittest.main()
