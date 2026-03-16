"""Tests for the three new research directions."""

from __future__ import annotations

import unittest

import numpy as np

from nvcentre_spin_simulation.nonequilibrium_analysis import (
    analyze_disorder_averaged_coherence,
    analyze_pulse_sequence_drift,
    fit_stretched_exponential,
    predict_nv_frequency_shift,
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
    _concurrence_2qubit,
    _min_bipartite_negativity,
    _partial_transpose_negativity,
    _three_tangle,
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


class TestFitUncertainty(unittest.TestCase):
    """A1: Verify fit_stretched_exponential returns uncertainty estimates."""

    def test_fit_returns_uncertainty(self) -> None:
        t = np.linspace(0.0, 5.0, 200)
        coherence = np.exp(-(t / 2.0) ** 3.0)
        fit = fit_stretched_exponential(t, coherence)
        self.assertIn("T2_err", fit)
        self.assertIn("n_err", fit)
        self.assertGreater(fit["T2_err"], 0.0)
        self.assertGreater(fit["n_err"], 0.0)
        self.assertTrue(np.isfinite(fit["T2_err"]))
        self.assertTrue(np.isfinite(fit["n_err"]))

    def test_fit_bootstrap_ci(self) -> None:
        t = np.linspace(0.0, 5.0, 200)
        t2_true, n_true = 2.0, 3.0
        coherence = np.exp(-(t / t2_true) ** n_true)
        fit = fit_stretched_exponential(t, coherence, bootstrap_ci=True, n_bootstrap=200)
        self.assertIn("T2_ci_lo", fit)
        self.assertIn("T2_ci_hi", fit)
        self.assertIn("n_ci_lo", fit)
        self.assertIn("n_ci_hi", fit)
        self.assertAlmostEqual(fit["T2_ci_lo"], t2_true, places=1)
        self.assertAlmostEqual(fit["T2_ci_hi"], t2_true, places=1)
        self.assertAlmostEqual(fit["n_ci_lo"], n_true, places=1)
        self.assertAlmostEqual(fit["n_ci_hi"], n_true, places=1)
        # CI should be narrow for clean synthetic data
        self.assertLess(fit["T2_ci_hi"] - fit["T2_ci_lo"], 0.5)
        self.assertLess(fit["n_ci_hi"] - fit["n_ci_lo"], 0.5)


class TestDisorderAnalysisSeeds(unittest.TestCase):
    """A2: Verify analyze_disorder_averaged_coherence reports seed-level variability."""

    def test_analysis_includes_seed_stats(self) -> None:
        scan = run_disorder_averaged_coherence_scan(
            n_bath_values=[1],
            bath_seeds=[0, 1],
            lambda_values=[1.0],
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.5,
            sequence="ramsey",
            cluster_sizes=[1],
            exact_n_bath_max=4,
        )
        analysis = analyze_disorder_averaged_coherence(scan)
        for row in analysis["fit_rows"]:
            self.assertIn("T2_err", row)
            self.assertIn("n_err", row)
            self.assertIn("T2_seed_mean", row)
            self.assertIn("T2_seed_std", row)
            self.assertIn("n_seed_mean", row)
            self.assertIn("n_seed_std", row)


class TestNullModelCoupling(unittest.TestCase):
    """A4: Verify nv_bath_coupling_scale parameter."""

    def test_null_model_zero_coupling_zero_negativity(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_cycles import run_exact_nonequilibrium_cycles
        model = build_nonequilibrium_bath_model(
            2, 5.0, 5.1,
            seed=1, dt=0.05, t_max=0.2,
            lambda_bb=5.0, cluster_max_size=2,
            nv_bath_coupling_scale=0.0,
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0",
            ),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        exact = run_exact_nonequilibrium_cycles(model, n_cycles=3, max_n_bath=4)
        for neg in exact.post_cycle_bath_entanglement_negativity:
            self.assertAlmostEqual(float(neg), 0.0, places=6)

    def test_coupling_scale_default_unchanged(self) -> None:
        from nvcentre_spin_simulation.interacting_bath_model import build_interacting_bath_model
        model_default = build_interacting_bath_model(
            2, 5.0, 5.1, seed=1, dt=0.05, t_max=0.2,
            lambda_bb=5.0, cluster_max_size=2,
        )
        model_explicit = build_interacting_bath_model(
            2, 5.0, 5.1, seed=1, dt=0.05, t_max=0.2,
            lambda_bb=5.0, cluster_max_size=2,
            nv_bath_coupling_scale=1.0,
        )
        for ch_d, ch_e in zip(model_default.channels, model_explicit.channels):
            np.testing.assert_allclose(ch_d.right_op, ch_e.right_op, atol=1e-14)


class TestTrajectoryConvergenceOutput(unittest.TestCase):
    """A3: Verify trajectory convergence scan returns correct structure."""

    def test_trajectory_convergence_output_structure(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_trajectory_convergence_scan
        result = run_trajectory_convergence_scan(
            n_bath=2, bath_seed=0,
            sample_counts=[8, 16],
            n_repeats=2,
            n_cycles=2,
            r_min=5.0, r_max=5.1,
            lambda_bb=1.0,
            dt=0.05, t_max=0.2,
            cluster_max_size=2,
        )
        self.assertEqual(result["study"], "trajectory-convergence")
        self.assertEqual(len(result["records"]), 2)
        for rec in result["records"]:
            self.assertIn("sample_count", rec)
            self.assertIn("mean_final_polarization", rec)
            self.assertIn("std_final_polarization", rec)
            self.assertIn("mean_final_coherence", rec)
            self.assertIn("std_final_coherence", rec)
            self.assertIn("mean_peak_negativity", rec)
            self.assertIn("std_peak_negativity", rec)
            self.assertEqual(len(rec["repeats"]), 2)


class TestMultipartiteEntanglement(unittest.TestCase):
    """Multipartite entanglement observables: concurrence, three-tangle, min bipartite negativity."""

    def test_concurrence_bell_state(self) -> None:
        """Bell state (|00> + |11>)/sqrt(2) has concurrence 1."""
        state = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        rho = np.outer(state, state.conj())
        c = _concurrence_2qubit(rho)
        self.assertAlmostEqual(c, 1.0, places=6)

    def test_concurrence_product_state(self) -> None:
        """Product state |00> has concurrence 0."""
        state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        rho = np.outer(state, state.conj())
        c = _concurrence_2qubit(rho)
        self.assertAlmostEqual(c, 0.0, places=6)

    def test_three_tangle_ghz(self) -> None:
        """GHZ state (|000> + |111>)/sqrt(2) has three-tangle = 1."""
        state = np.zeros(8, dtype=np.complex128)
        state[0] = 1.0 / np.sqrt(2.0)
        state[7] = 1.0 / np.sqrt(2.0)
        tau = _three_tangle(state)
        self.assertAlmostEqual(tau, 1.0, places=4)

    def test_three_tangle_w_state(self) -> None:
        """W state (|001> + |010> + |100>)/sqrt(3) has three-tangle = 0."""
        state = np.zeros(8, dtype=np.complex128)
        state[1] = 1.0 / np.sqrt(3.0)  # |001>
        state[2] = 1.0 / np.sqrt(3.0)  # |010>
        state[4] = 1.0 / np.sqrt(3.0)  # |100>
        tau = _three_tangle(state)
        self.assertAlmostEqual(tau, 0.0, places=4)

    def test_three_tangle_product_state(self) -> None:
        """Product state |000> has three-tangle = 0."""
        state = np.zeros(8, dtype=np.complex128)
        state[0] = 1.0
        tau = _three_tangle(state)
        self.assertAlmostEqual(tau, 0.0, places=10)

    def test_min_bipartite_negativity_product_state(self) -> None:
        """Product state has zero min bipartite negativity."""
        state = np.zeros(8, dtype=np.complex128)
        state[0] = 1.0
        neg = _min_bipartite_negativity(state, 3)
        self.assertAlmostEqual(neg, 0.0, places=10)

    def test_min_bipartite_negativity_ghz(self) -> None:
        """GHZ state should have positive min bipartite negativity."""
        state = np.zeros(8, dtype=np.complex128)
        state[0] = 1.0 / np.sqrt(2.0)
        state[7] = 1.0 / np.sqrt(2.0)
        neg = _min_bipartite_negativity(state, 3)
        self.assertGreater(neg, 0.0)

    def test_exact_cycles_include_multipartite(self) -> None:
        """Exact nonequilibrium cycles for n_bath=3 include three-tangle and min bipartite negativity."""
        model = build_nonequilibrium_bath_model(
            3, 5.0, 5.1,
            seed=1, dt=0.05, t_max=0.2,
            lambda_bb=5.0, cluster_max_size=3,
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0"
            ),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        exact = run_exact_nonequilibrium_cycles(model, n_cycles=3, max_n_bath=4)
        self.assertIsNotNone(exact.post_cycle_three_tangle)
        self.assertEqual(len(exact.post_cycle_three_tangle), 3)
        self.assertIsNotNone(exact.post_cycle_min_bipartite_negativity)
        self.assertEqual(len(exact.post_cycle_min_bipartite_negativity), 3)
        self.assertTrue(np.all(np.isfinite(exact.post_cycle_three_tangle)))
        self.assertTrue(np.all(np.isfinite(exact.post_cycle_min_bipartite_negativity)))


class TestClusterConvergence(unittest.TestCase):
    """Cluster-size convergence study."""

    def test_cluster_convergence_scan_runs(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_cluster_convergence_scan
        result = run_cluster_convergence_scan(
            n_bath_values=[2],
            cluster_sizes=[1, 2],
            bath_seeds=[0],
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.5,
            n_samples=8,
            exact_n_bath_max=4,
        )
        self.assertEqual(result["study"], "cluster-convergence")
        self.assertEqual(len(result["records"]), 2)  # 2 cluster sizes
        for rec in result["records"]:
            self.assertIn("t2_ratio", rec)


class TestMultiSequenceCoherence(unittest.TestCase):
    """Multi-sequence coherence scan."""

    def test_multi_sequence_scan_runs(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_multi_sequence_coherence_scan
        from nvcentre_spin_simulation.nonequilibrium_analysis import analyze_multi_sequence_coherence
        result = run_multi_sequence_coherence_scan(
            sequences=["ramsey", "hahn"],
            n_bath_values=[1],
            bath_seeds=[0],
            lambda_values=[1.0],
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.5,
            cluster_sizes=[1],
            exact_n_bath_max=4,
        )
        self.assertEqual(result["study"], "multi-sequence-coherence")
        self.assertEqual(len(result["records"]), 1)
        self.assertEqual(len(result["records"][0]["sequence_results"]), 2)
        analysis = analyze_multi_sequence_coherence(result)
        self.assertIn("exponents", analysis)


class TestSecularComparison(unittest.TestCase):
    """Secular vs non-secular comparison."""

    def test_secular_nonsecular_agree_at_high_field(self) -> None:
        """At high B_z, secular and non-secular should give similar results."""
        from nvcentre_spin_simulation.interacting_bath_model import build_interacting_bath_model
        from nvcentre_spin_simulation.interacting_exact import propagate_exact_interacting_observables
        model_sec = build_interacting_bath_model(
            2, 5.0, 5.1, seed=0, dt=0.05, t_max=0.5,
            lambda_bb=1.0, cluster_max_size=2, B_z=1.0,
            secular_approximation=True,
        )
        model_nonsec = build_interacting_bath_model(
            2, 5.0, 5.1, seed=0, dt=0.05, t_max=0.5,
            lambda_bb=1.0, cluster_max_size=2, B_z=1.0,
            secular_approximation=False,
        )
        exact_sec = propagate_exact_interacting_observables(model_sec, max_n_bath=4)
        exact_nonsec = propagate_exact_interacting_observables(model_nonsec, max_n_bath=4)
        # At high field, coherence should be similar (within a few percent)
        np.testing.assert_allclose(
            exact_sec.coherence_0m1, exact_nonsec.coherence_0m1,
            atol=0.05, rtol=0.05,
        )


class TestThermalBathInitialization(unittest.TestCase):
    """Thermal bath initial state mode."""

    def test_thermal_mode_produces_valid_states(self) -> None:
        model = build_nonequilibrium_bath_model(
            2, 5.0, 5.1,
            seed=1, dt=0.05, t_max=0.2,
            lambda_bb=1.0, cluster_max_size=2,
            bath_initial_state_mode="thermal",
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0"
            ),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        # The bath state should be normalized
        norm = float(np.linalg.norm(model.initial_bath_state))
        self.assertAlmostEqual(norm, 1.0, places=10)
        # Factor states should also be normalized
        for state in model.initial_factor_states:
            self.assertAlmostEqual(float(np.linalg.norm(state)), 1.0, places=10)


class TestUnconditionalCycles(unittest.TestCase):
    """Verify unconditional measurement produces valid density matrix and less entanglement."""

    def test_unconditional_returns_finite_histories(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_cycles import run_exact_unconditional_cycles
        model = build_nonequilibrium_bath_model(
            2, 5.0, 5.1,
            seed=1, dt=0.05, t_max=0.2,
            lambda_bb=5.0,
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0",
            ),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        result = run_exact_unconditional_cycles(model, n_cycles=3, max_n_bath=4)
        self.assertEqual(len(result.cycle_indices), 3)
        self.assertTrue(np.all(np.isfinite(result.post_cycle_bath_polarization_z)))
        self.assertTrue(np.all(np.isfinite(result.post_cycle_bath_entanglement_negativity)))
        # Unconditional always has keep_probability = 1.0
        self.assertTrue(np.allclose(result.keep_probability, 1.0))

    def test_unconditional_negativity_leq_conditioned(self) -> None:
        """Conditioned measurement should produce >= entanglement than unconditional."""
        from nvcentre_spin_simulation.nonequilibrium_cycles import run_exact_unconditional_cycles
        model = build_nonequilibrium_bath_model(
            2, 5.0, 10.0,
            seed=0, dt=0.02, t_max=1.0,
            lambda_bb=5.0, B_z=0.0,
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0",
            ),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        conditioned = run_exact_nonequilibrium_cycles(model, n_cycles=6, max_n_bath=4)
        unconditional = run_exact_unconditional_cycles(model, n_cycles=6, max_n_bath=4)

        cond_peak = float(np.max(conditioned.post_cycle_bath_entanglement_negativity))
        uncond_peak = float(np.max(unconditional.post_cycle_bath_entanglement_negativity))
        # Unconditional should not greatly exceed conditioned
        self.assertLessEqual(uncond_peak, cond_peak + 0.1)


class TestMeasurementConditioningScan(unittest.TestCase):
    """Integration test for measurement conditioning comparison scan."""

    def test_conditioning_scan_runs(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_measurement_conditioning_comparison
        result = run_measurement_conditioning_comparison(
            n_bath_values=[2],
            bath_seeds=[0, 1],
            n_cycles=3,
            r_min=5.0, r_max=5.1,
            dt=0.05, t_max=0.2,
            lambda_bb=5.0,
            exact_n_bath_max=4,
        )
        self.assertEqual(result["study"], "measurement-conditioning")
        self.assertEqual(len(result["records"]), 2)
        for rec in result["records"]:
            self.assertIn("conditioned", rec)
            self.assertIn("unconditional", rec)
            self.assertIsNotNone(rec["conditioned"])
            self.assertIsNotNone(rec["unconditional"])


class TestGcceBlindSpotScan(unittest.TestCase):
    """Integration test for gCCE blind spot comparison."""

    def test_blind_spot_scan_runs(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_gcce_blind_spot_comparison
        result = run_gcce_blind_spot_comparison(
            n_bath_values=[2],
            bath_seeds=[0],
            n_cycles=3,
            r_min=5.0, r_max=5.1,
            dt=0.05, t_max=0.2,
            lambda_bb=5.0,
            exact_n_bath_max=4,
        )
        self.assertEqual(result["study"], "gcce-blind-spot")
        self.assertGreater(len(result["records"]), 0)
        rec = result["records"][0]
        self.assertIsNotNone(rec["exact"])
        self.assertIn("pycce", rec)


class TestBathStateEngineeringScan(unittest.TestCase):
    """Different protocols produce measurably different final bath states."""

    def test_engineering_scan_runs(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_bath_state_engineering_scan
        result = run_bath_state_engineering_scan(
            n_bath_values=[2],
            bath_seeds=[0],
            n_cycles=4,
            r_min=5.0, r_max=5.1,
            dt=0.05, t_max=0.2,
            lambda_bb=5.0,
            reset_probabilities=[1.0, 0.25],
            sequences=["ramsey", "hahn"],
            exact_n_bath_max=4,
        )
        self.assertEqual(result["study"], "bath-state-engineering")
        self.assertGreater(len(result["records"]), 0)
        rec = result["records"][0]
        protocols = rec["protocols"]
        self.assertEqual(len(protocols), 4)  # 2 sequences x 2 reset probs

    def test_different_protocols_produce_different_states(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_bath_state_engineering_scan
        result = run_bath_state_engineering_scan(
            n_bath_values=[2],
            bath_seeds=[0],
            n_cycles=6,
            r_min=5.0, r_max=10.0,
            dt=0.02, t_max=1.0,
            lambda_bb=5.0,
            reset_probabilities=[1.0, 0.25],
            sequences=["ramsey", "hahn"],
            exact_n_bath_max=4,
        )
        rec = result["records"][0]
        final_polarizations = []
        for p in rec["protocols"]:
            pol = p["exact"]["post_cycle_bath_polarization_z"]
            final_polarizations.append(pol[-1])
        spread = max(final_polarizations) - min(final_polarizations)
        self.assertGreater(spread, 1e-6,
                           "Different protocols should produce different bath states")


class TestResetProbabilityDensityMatrix(unittest.TestCase):
    """Verify density-matrix solver handles reset_probability correctly."""

    def _build_model(self, reset_probability: float, n_bath: int = 2) -> "NonequilibriumBathModel":
        return build_nonequilibrium_bath_model(
            n_bath, 5.0, 10.0,
            seed=0, dt=0.02, t_max=1.0,
            lambda_bb=5.0, B_z=0.0,
            measurement_protocol=MeasurementProtocol(
                mode="conditioned_projective", kept_outcome_label="ms0",
            ),
            reset_protocol=ResetProtocol(reset_probability=reset_probability),
        )

    def test_p1_reproduces_old_behavior(self) -> None:
        """At p=1.0, density-matrix solver should produce finite, reasonable results."""
        model = self._build_model(1.0)
        result = run_exact_nonequilibrium_cycles(model, n_cycles=4, max_n_bath=4)
        self.assertEqual(len(result.cycle_indices), 4)
        self.assertTrue(np.all(np.isfinite(result.post_cycle_bath_polarization_z)))
        self.assertTrue(np.all(np.isfinite(result.post_cycle_bath_entanglement_negativity)))
        self.assertTrue(np.all(np.isfinite(result.keep_probability)))
        self.assertTrue(np.all(result.keep_probability > 0))
        self.assertTrue(np.all(result.keep_probability <= 1.0 + 1e-10))

    def test_p05_differs_from_p1(self) -> None:
        """At p=0.5, the NV start state is mixed, producing different coherence and keep probability."""
        model_p1 = self._build_model(1.0)
        model_p05 = self._build_model(0.5)
        result_p1 = run_exact_nonequilibrium_cycles(model_p1, n_cycles=4, max_n_bath=4)
        result_p05 = run_exact_nonequilibrium_cycles(model_p05, n_cycles=4, max_n_bath=4)
        # At p=1.0, NV starts in |+x> superposition -> coherence ~0.5
        # At p=0.5, NV starts in mixed state -> coherence ~0.25
        coherence_diff = np.max(np.abs(
            result_p1.pre_measurement_coherence - result_p05.pre_measurement_coherence
        ))
        self.assertGreater(coherence_diff, 0.1,
                           "p=0.5 and p=1.0 should produce very different NV coherence")
        # Keep probability also changes with NV start state
        prob_diff = np.max(np.abs(
            result_p1.keep_probability - result_p05.keep_probability
        ))
        self.assertGreater(prob_diff, 0.1,
                           "p=0.5 and p=1.0 should produce different keep probabilities")

    def test_p0_uses_measurement_eigenstate(self) -> None:
        """At p=0.0, NV is always re-prepared in |meas> = |0>, giving keep_prob ~1.0."""
        model_p0 = self._build_model(0.0)
        result_p0 = run_exact_nonequilibrium_cycles(model_p0, n_cycles=4, max_n_bath=4)
        self.assertTrue(np.all(np.isfinite(result_p0.post_cycle_bath_polarization_z)))
        # At p=0, NV starts in |ms=0> every cycle. Projecting onto ms=0 should
        # give high keep probability.
        self.assertTrue(np.all(result_p0.keep_probability > 0.9),
                        "At p=0, NV starts in measurement eigenstate so keep_prob should be ~1")
        # Coherence should be very small (no superposition)
        self.assertTrue(np.all(result_p0.pre_measurement_coherence < 0.05),
                        "At p=0, NV starts in |0>, not a superposition, so coherence should be ~0")

    def test_results_are_finite_and_valid(self) -> None:
        """All observables should be finite for any valid reset probability."""
        for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
            model = self._build_model(p)
            result = run_exact_nonequilibrium_cycles(model, n_cycles=3, max_n_bath=4)
            self.assertTrue(np.all(np.isfinite(result.post_cycle_bath_polarization_z)),
                            f"Non-finite polarization at p={p}")
            self.assertTrue(np.all(np.isfinite(result.post_cycle_bath_entanglement_negativity)),
                            f"Non-finite negativity at p={p}")
            self.assertTrue(np.all(np.isfinite(result.pre_measurement_coherence)),
                            f"Non-finite coherence at p={p}")


class TestBathConfigThreading(unittest.TestCase):
    """Phase 1A: Verify bath_config parameter threads through model builders."""

    def test_build_nv_bath_model_with_bath_config(self) -> None:
        from nvcentre_spin_simulation.experimental_geometry import load_experimental_bath
        from nvcentre_spin_simulation.nv_bath_model import build_nv_bath_model
        config = load_experimental_bath(
            "data/experimental/van-de-stolpe-like-4spin.csv", freq_unit_hz=1e5,
        )
        model = build_nv_bath_model(
            config.n_bath, 0.0, 100.0,
            dt=0.05, t_max=0.2, bath_config=config, freq_unit_hz=1e5,
        )
        self.assertEqual(model.n_bath, 4)
        np.testing.assert_allclose(model.bath_config.positions, config.positions)

    def test_build_nv_bath_model_without_bath_config_unchanged(self) -> None:
        from nvcentre_spin_simulation.nv_bath_model import build_nv_bath_model
        model = build_nv_bath_model(2, 5.0, 5.1, seed=0, dt=0.05, t_max=0.2)
        self.assertEqual(model.n_bath, 2)
        self.assertIsNotNone(model.bath_config)


class TestBzEntanglementCrossover(unittest.TestCase):
    """Phase 1B: Smoke test for B_z entanglement crossover runner."""

    def test_bz_crossover_smoke(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_bz_entanglement_crossover
        result = run_bz_entanglement_crossover(
            n_bath=2,
            bath_seeds=[0],
            B_z_values=[0.0, 1.0],
            n_cycles=2,
            r_min=5.0, r_max=5.1,
            dt=0.05, t_max=0.2,
            lambda_bb=5.0,
            exact_n_bath_max=4,
        )
        self.assertEqual(result["study"], "bz-entanglement-crossover")
        self.assertEqual(len(result["records"]), 2)
        for rec in result["records"]:
            self.assertIn("mean_peak_negativity", rec)
            self.assertIn("std_peak_negativity", rec)
            self.assertTrue(np.isfinite(rec["mean_peak_negativity"]))

    def test_bz_crossover_entanglement_decreases_with_field(self) -> None:
        """At higher B_z, entanglement should decrease (Ising no-go)."""
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_bz_entanglement_crossover
        result = run_bz_entanglement_crossover(
            n_bath=2,
            bath_seeds=[0],
            B_z_values=[0.0, 10.0],
            n_cycles=4,
            r_min=5.0, r_max=10.0,
            dt=0.02, t_max=1.0,
            lambda_bb=5.0,
            exact_n_bath_max=4,
        )
        neg_low_field = result["records"][0]["mean_peak_negativity"]
        neg_high_field = result["records"][1]["mean_peak_negativity"]
        self.assertGreaterEqual(neg_low_field, neg_high_field - 0.01,
                                "Entanglement should be higher at low B_z")


class TestExperimentalGeometryComparison(unittest.TestCase):
    """Phase 1C: Smoke test for experimental geometry comparison."""

    def test_experimental_geometry_smoke(self) -> None:
        from nvcentre_spin_simulation.nonequilibrium_experiments import run_experimental_geometry_comparison
        result = run_experimental_geometry_comparison(
            csv_path="data/experimental/van-de-stolpe-like-4spin.csv",
            random_seeds=[0, 1],
            n_cycles=2,
            dt=0.05, t_max=0.2,
            lambda_bb=5.0,
            exact_n_bath_max=6,
        )
        self.assertEqual(result["study"], "experimental-geometry")
        self.assertEqual(result["n_bath"], 4)
        self.assertIn("experimental", result)
        self.assertEqual(len(result["random_records"]), 2)
        exp_exact = result["experimental"]["exact"]
        self.assertIn("post_cycle_bath_entanglement_negativity", exp_exact)


class TestPredictNvFrequencyShift(unittest.TestCase):
    """Phase 2A: NV frequency shift prediction from bath polarization."""

    def test_known_2spin_coupling(self) -> None:
        """Hand-calculated shift for 2 spins with known A_zz and polarization."""
        # Two bath spins with A_zz = 10.0 and 5.0 (simulation units)
        coupling_tensors = np.zeros((2, 3, 3))
        coupling_tensors[0, 2, 2] = 10.0  # A_zz for spin 0
        coupling_tensors[1, 2, 2] = 5.0   # A_zz for spin 1
        polarization_z = np.array([0.3, -0.1])
        # delta_omega = 10.0*0.3 + 5.0*(-0.1) = 3.0 - 0.5 = 2.5 sim units
        result = predict_nv_frequency_shift(coupling_tensors, polarization_z)
        self.assertAlmostEqual(result["shift_sim_units"], 2.5, places=10)
        # shift_khz = 2.5 * 1e5 / 1e3 = 250.0 kHz
        self.assertAlmostEqual(result["shift_khz"], 250.0, places=6)
        # ramsey_phase = 2.5 * 2*pi * 5.0 = 25*pi ~ 78.54
        self.assertAlmostEqual(result["ramsey_phase_rad"], 2.5 * 2.0 * np.pi * 5.0, places=6)

    def test_zero_polarization_gives_zero_shift(self) -> None:
        coupling_tensors = np.zeros((3, 3, 3))
        coupling_tensors[0, 2, 2] = 100.0
        coupling_tensors[1, 2, 2] = 50.0
        coupling_tensors[2, 2, 2] = 25.0
        polarization_z = np.zeros(3)
        result = predict_nv_frequency_shift(coupling_tensors, polarization_z)
        self.assertAlmostEqual(result["shift_sim_units"], 0.0, places=10)
        self.assertAlmostEqual(result["shift_khz"], 0.0, places=10)

    def test_shape_mismatch_raises(self) -> None:
        coupling_tensors = np.zeros((2, 3, 3))
        polarization_z = np.array([0.1, 0.2, 0.3])  # wrong length
        with self.assertRaises(ValueError):
            predict_nv_frequency_shift(coupling_tensors, polarization_z)


if __name__ == "__main__":
    unittest.main()
