from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from nvcentre_spin_simulation.clustered_breuer import run_clustered_breuer_ensemble
from nvcentre_spin_simulation.nonequilibrium_analysis import (
    build_nonequilibrium_paper_report,
    build_nonequilibrium_report,
    save_nonequilibrium_inference_plot,
    save_nonequilibrium_paper_report_json,
    save_nonequilibrium_paper_report_markdown,
    save_nonequilibrium_parameter_table_tex,
    save_nonequilibrium_report_json,
    save_nonequilibrium_report_markdown,
    save_nonequilibrium_robustness_table_tex,
    save_nonequilibrium_scaling_plot,
)
from nvcentre_spin_simulation.nonequilibrium_bath_model import (
    MeasurementProtocol,
    ResetProtocol,
    build_nonequilibrium_bath_model,
)
from nvcentre_spin_simulation.nonequilibrium_cycles import (
    run_clustered_breuer_cycle_ensemble,
    run_exact_nonequilibrium_cycles,
    run_nonequilibrium_trajectory,
)
from nvcentre_spin_simulation.nonequilibrium_experiments import (
    run_bath_state_inference_scan,
    run_breuer_cce_benchmark,
    run_metastability_scan,
    run_nonequilibrium_paper_dataset,
    run_nonequilibrium_robustness_scan,
    run_nonequilibrium_scaling_scan,
    run_reset_rate_phase_scan,
)


class NonequilibriumBathTests(unittest.TestCase):

    def test_exact_nonequilibrium_cycles_return_finite_histories(self) -> None:
        model = build_nonequilibrium_bath_model(
            1,
            5.0,
            5.1,
            seed=1,
            dt=0.05,
            t_max=0.2,
            lambda_bb=5.0,
            measurement_protocol=MeasurementProtocol(mode="conditioned_projective", kept_outcome_label="ms0"),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )
        exact = run_exact_nonequilibrium_cycles(model, n_cycles=3, max_n_bath=4)
        self.assertEqual(len(exact.cycle_indices), 3)
        self.assertTrue(np.all(exact.keep_probability > 0.0))
        self.assertTrue(np.all(np.isfinite(exact.post_cycle_bath_polarization_z)))

    def test_reset_protocol_sets_system_target_after_cycle(self) -> None:
        model = build_nonequilibrium_bath_model(
            1,
            5.0,
            5.1,
            seed=2,
            dt=0.05,
            t_max=0.1,
            sequence="ramsey",
            measurement_protocol=MeasurementProtocol(mode="none"),
            reset_protocol=ResetProtocol(target_state_label="ms0", reset_probability=1.0),
        )
        trajectory = run_nonequilibrium_trajectory(
            model,
            np.random.default_rng(123),
            n_cycles=1,
            solver="jump",
        )
        expected = model.reset_target_state / np.linalg.norm(model.reset_target_state)
        self.assertTrue(np.allclose(trajectory.states[0], expected))

    def test_zero_reset_one_cycle_matches_coherent_jump_ensemble(self) -> None:
        model = build_nonequilibrium_bath_model(
            1,
            5.0,
            5.1,
            seed=3,
            dt=0.05,
            t_max=0.1,
            sequence="ramsey",
            measurement_protocol=MeasurementProtocol(mode="none"),
            reset_protocol=ResetProtocol(reset_probability=0.0),
            bath_initial_state_mode="up",
        )
        coherent = run_clustered_breuer_ensemble(
            model.interacting_model,
            n_samples=32,
            seed=321,
            solver="jump",
            workers=1,
        )
        nonequilibrium = run_clustered_breuer_cycle_ensemble(
            model,
            n_cycles=1,
            n_samples=32,
            seed=321,
            solver="jump",
            workers=1,
        )
        self.assertAlmostEqual(
            nonequilibrium.pre_measurement_coherence[0],
            float(np.abs(coherent.mean_rho_0m1[-1])),
            places=6,
        )

    def test_nonequilibrium_scans_and_report_run(self) -> None:
        metastability = run_metastability_scan(
            n_bath_values=[1],
            bath_seeds=[0, 1],
            sequences=["ramsey"],
            lambda_values=[1.0],
            reset_probabilities=[0.25, 1.0],
            n_cycles=2,
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.1,
            sample_count=8,
            cluster_sizes=[1, 2],
            solvers=["jump"],
            workers=1,
            exact_n_bath_max=4,
        )
        phase = run_reset_rate_phase_scan(
            n_bath_values=[1],
            bath_seeds=[0],
            sequences=["ramsey"],
            lambda_values=[1.0],
            reset_probabilities=[0.25, 1.0],
            n_cycles=2,
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.1,
            sample_count=4,
            cluster_sizes=[1, 2],
            solvers=["jump"],
            workers=1,
            exact_n_bath_max=4,
        )
        benchmark = run_breuer_cce_benchmark(
            n_bath_values=[1],
            bath_seeds=[0],
            sequences=["ramsey"],
            n_cycles=2,
            r_min=5.0,
            r_max=5.1,
            lambda_values=[1.0, 5.0],
            reset_probabilities=[0.25, 1.0],
            dt=0.05,
            t_max=0.1,
            sample_count=8,
            cluster_sizes=[1, 2],
            solvers=["jump"],
            workers=1,
            exact_n_bath_max=4,
        )
        inference = run_bath_state_inference_scan(
            n_bath_values=[1],
            bath_seeds=[0, 1, 2, 3],
            sequences=["ramsey"],
            lambda_values=[1.0, 5.0],
            reset_probabilities=[0.25, 1.0],
            n_cycles=4,
            r_min=5.0,
            r_max=5.1,
            sample_count=4,
            dt=0.05,
            t_max=0.1,
            early_cycle_count=2,
            label_quantile=0.5,
            label_source="exact",
            exact_n_bath_max=4,
            workers=1,
        )
        robustness = run_nonequilibrium_robustness_scan(
            slice_specs=[
                {"label": "tight", "r_min": 5.0, "r_max": 5.1},
                {"label": "shifted", "r_min": 5.1, "r_max": 5.2},
            ],
            n_bath_values=[1],
            bath_seeds=[0],
            inference_bath_seeds=[0, 1, 2, 3],
            sequences=["ramsey"],
            lambda_values=[1.0],
            reset_probabilities=[0.25, 1.0],
            benchmark_reset_probabilities=[1.0],
            n_cycles=4,
            dt=0.05,
            t_max=0.1,
            metastability_sample_count=4,
            benchmark_sample_count=4,
            inference_sample_count=4,
            cluster_sizes=[1, 2],
            metastability_cluster_sizes=[1, 2],
            benchmark_solvers=["jump"],
            metastability_solvers=["jump"],
            workers=1,
            exact_n_bath_max=4,
            early_cycle_count=2,
            label_quantile=0.5,
            label_source="exact",
        )
        report = build_nonequilibrium_report(metastability, benchmark, inference, robustness)
        self.assertEqual(metastability["study"], "nonequilibrium-metastability-scan")
        self.assertEqual(phase["study"], "nonequilibrium-reset-rate-phase-scan")
        self.assertEqual(benchmark["study"], "nonequilibrium-breuer-benchmark")
        self.assertEqual(inference["study"], "nonequilibrium-bath-state-inference-scan")
        self.assertEqual(robustness["study"], "nonequilibrium-robustness-scan")
        self.assertIn("summary", report)
        self.assertIn("refinement_counts", report["benchmark"])
        self.assertEqual(inference["summary"]["label_score_name"], "late_response_score")
        self.assertEqual(inference["summary"]["early_cycle_count"], 2)
        self.assertGreater(inference["summary"]["positive_label_count"], 0)
        self.assertGreater(inference["summary"]["negative_label_count"], 0)
        self.assertIn("early_metrics", inference["records"][0])
        self.assertIn("late_metrics", inference["records"][0])
        self.assertIn("label_score", inference["records"][0])
        self.assertEqual(inference["records"][0]["label_source_used"], "exact")
        self.assertIsNotNone(report["robustness"])
        self.assertEqual(report["robustness"]["n_slices"], 2)
        self.assertEqual(len(report["robustness"]["rows"]), 2)

        temp_dir = Path(tempfile.mkdtemp(prefix="nonequilibrium_report_test_"))
        json_path = temp_dir / "nonequilibrium-report.json"
        md_path = temp_dir / "nonequilibrium-report.md"
        save_nonequilibrium_report_json(report, json_path)
        save_nonequilibrium_report_markdown(report, md_path)
        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        self.assertIn("Nonequilibrium NV-13C Reset Platform Report", md_path.read_text(encoding="utf-8"))

    def test_nonequilibrium_paper_dataset_and_report_run(self) -> None:
        dataset = run_nonequilibrium_paper_dataset(
            core_slice_specs=[
                {"label": "tight", "r_min": 5.0, "r_max": 5.1},
                {"label": "shifted", "r_min": 5.1, "r_max": 5.2},
            ],
            extension_slice_specs=[
                {"label": "large", "r_min": 5.0, "r_max": 5.2, "exact_anchor_enabled": False, "include_inference": False},
            ],
            core_n_bath_values=[1],
            extension_n_bath_values=[2],
            bath_seeds=[0],
            inference_bath_seeds=[0, 1, 2, 3],
            sequences=["ramsey"],
            lambda_values=[1.0],
            reset_probabilities=[0.25, 1.0],
            benchmark_reset_probabilities=[1.0],
            n_cycles=4,
            dt=0.05,
            t_max=0.1,
            metastability_sample_count=4,
            benchmark_sample_count=4,
            inference_sample_count=4,
            cluster_sizes=[1, 2],
            metastability_cluster_sizes=[1, 2],
            workers=1,
            exact_n_bath_max=4,
            early_cycle_count=2,
            label_quantile=0.5,
            label_source="exact",
        )
        scaling = run_nonequilibrium_scaling_scan(
            n_bath_values=[1, 2],
            bath_seeds=[0],
            sequences=["ramsey"],
            lambda_values=[1.0],
            reset_probabilities=[1.0],
            cluster_sizes=[1, 2],
            n_cycles=4,
            r_min=5.0,
            r_max=5.1,
            dt=0.05,
            t_max=0.1,
            sample_count=4,
            solvers=["jump"],
            workers=1,
        )
        report = build_nonequilibrium_paper_report(dataset, scaling)
        self.assertEqual(dataset["study"], "nonequilibrium-paper-dataset")
        self.assertEqual(scaling["study"], "nonequilibrium-scaling-scan")
        self.assertIn("paper_gates", report["summary"])
        self.assertIn("parameter_rows", report["dataset"])
        self.assertEqual(len(report["dataset"]["core_robustness"]["rows"]), 2)
        self.assertEqual(len(report["dataset"]["extension_rows"]), 1)

        temp_dir = Path(tempfile.mkdtemp(prefix="nonequilibrium_paper_report_test_"))
        report_json_path = temp_dir / "nonequilibrium-paper-report.json"
        report_md_path = temp_dir / "nonequilibrium-paper-report.md"
        inference_plot_path = temp_dir / "nonequilibrium-inference.png"
        scaling_plot_path = temp_dir / "nonequilibrium-scaling.png"
        parameter_table_path = temp_dir / "nonequilibrium-parameters.tex"
        robustness_table_path = temp_dir / "nonequilibrium-robustness.tex"

        main_slice = dataset["core_robustness_scan"]["slice_results"][0]
        save_nonequilibrium_paper_report_json(report, report_json_path)
        save_nonequilibrium_paper_report_markdown(report, report_md_path)
        save_nonequilibrium_inference_plot(main_slice["inference_scan"], inference_plot_path)
        save_nonequilibrium_scaling_plot(scaling, scaling_plot_path)
        save_nonequilibrium_parameter_table_tex(report, parameter_table_path)
        save_nonequilibrium_robustness_table_tex(report, robustness_table_path)

        self.assertTrue(report_json_path.exists())
        self.assertTrue(report_md_path.exists())
        self.assertTrue(inference_plot_path.exists())
        self.assertTrue(scaling_plot_path.exists())
        self.assertTrue(parameter_table_path.exists())
        self.assertTrue(robustness_table_path.exists())
        self.assertIn("Paper-First Nonequilibrium NV-13C Dataset Report", report_md_path.read_text(encoding="utf-8"))
        self.assertIn("Parameter & Value", parameter_table_path.read_text(encoding="utf-8"))

    def test_run_study_skip_existing_preserves_json_timestamp(self) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="nonequilibrium_skip_existing_test_"))
        json_out = temp_dir / "scaling.json"
        manifest_path = temp_dir / "manifest.json"
        manifest = {
            "study": "nonequilibrium-scaling",
            "skip_existing": True,
            "json_out": str(json_out),
            "parameters": {
                "n_bath_values": [1],
                "bath_seeds": [0],
                "sequences": ["ramsey"],
                "lambda_values": [1.0],
                "reset_probabilities": [1.0],
                "cluster_sizes": [1],
                "n_cycles": 2,
                "r_min": 5.0,
                "r_max": 5.1,
                "dt": 0.05,
                "t_max": 0.1,
                "sample_count": 2,
                "solvers": ["jump"],
                "workers": 1
            }
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "nvcentre_spin_simulation.run_study",
            "--manifest",
            str(manifest_path),
        ]
        subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
        first_mtime = json_out.stat().st_mtime
        time.sleep(1.0)
        subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
        second_mtime = json_out.stat().st_mtime
        self.assertEqual(first_mtime, second_mtime)


class StateVectorFastPathTests(unittest.TestCase):
    """Verify state-vector fast path matches density-matrix path."""

    def _run_both_paths(self, n_bath: int, n_cycles: int = 5, sequence: str = "ramsey"):
        """Run exact cycles with both DM and state-vector paths, return results."""
        from nvcentre_spin_simulation.nonequilibrium_cycles import run_exact_nonequilibrium_cycles

        model = build_nonequilibrium_bath_model(
            n_bath,
            5.0,
            5.0 + 0.1 * n_bath,
            seed=42,
            dt=0.05,
            t_max=0.2,
            lambda_bb=5.0,
            sequence=sequence,
            measurement_protocol=MeasurementProtocol(mode="conditioned_projective", kept_outcome_label="ms0"),
            reset_protocol=ResetProtocol(reset_probability=1.0),
        )

        # State-vector path (the default for p=1.0)
        sv_result = run_exact_nonequilibrium_cycles(model, n_cycles=n_cycles, max_n_bath=max(n_bath, 4))

        # Force density-matrix path by temporarily patching reset_probability
        original_rp = model.reset_protocol.reset_probability
        # We need to create a model with p just below the threshold
        model_dm = build_nonequilibrium_bath_model(
            n_bath,
            5.0,
            5.0 + 0.1 * n_bath,
            seed=42,
            dt=0.05,
            t_max=0.2,
            lambda_bb=5.0,
            sequence=sequence,
            measurement_protocol=MeasurementProtocol(mode="conditioned_projective", kept_outcome_label="ms0"),
            reset_protocol=ResetProtocol(reset_probability=1.0 - 1e-11),
        )
        dm_result = run_exact_nonequilibrium_cycles(model_dm, n_cycles=n_cycles, max_n_bath=max(n_bath, 4))

        return sv_result, dm_result

    def test_statevector_matches_dm_n3_ramsey(self):
        sv, dm = self._run_both_paths(n_bath=3, n_cycles=5, sequence="ramsey")
        np.testing.assert_allclose(sv.pre_measurement_mean_sx, dm.pre_measurement_mean_sx, atol=1e-8)
        np.testing.assert_allclose(sv.pre_measurement_mean_sy, dm.pre_measurement_mean_sy, atol=1e-8)
        np.testing.assert_allclose(sv.pre_measurement_mean_sz, dm.pre_measurement_mean_sz, atol=1e-8)
        np.testing.assert_allclose(sv.pre_measurement_coherence, dm.pre_measurement_coherence, atol=1e-8)
        np.testing.assert_allclose(sv.keep_probability, dm.keep_probability, atol=1e-8)
        np.testing.assert_allclose(sv.post_cycle_bath_polarization_z, dm.post_cycle_bath_polarization_z, atol=1e-8)
        np.testing.assert_allclose(sv.post_cycle_bath_entropy_proxy, dm.post_cycle_bath_entropy_proxy, atol=1e-8)
        np.testing.assert_allclose(sv.post_cycle_bath_entanglement_negativity, dm.post_cycle_bath_entanglement_negativity, atol=1e-8)
        np.testing.assert_allclose(sv.nv_bath_linear_entropy, dm.nv_bath_linear_entropy, atol=1e-8)

    def test_statevector_matches_dm_n4_ramsey(self):
        sv, dm = self._run_both_paths(n_bath=4, n_cycles=3, sequence="ramsey")
        np.testing.assert_allclose(sv.pre_measurement_coherence, dm.pre_measurement_coherence, atol=1e-8)
        np.testing.assert_allclose(sv.keep_probability, dm.keep_probability, atol=1e-8)
        np.testing.assert_allclose(sv.post_cycle_bath_polarization_z, dm.post_cycle_bath_polarization_z, atol=1e-8)
        np.testing.assert_allclose(sv.post_cycle_bath_entanglement_negativity, dm.post_cycle_bath_entanglement_negativity, atol=1e-8)

    def test_statevector_matches_dm_n3_hahn(self):
        sv, dm = self._run_both_paths(n_bath=3, n_cycles=3, sequence="hahn")
        np.testing.assert_allclose(sv.pre_measurement_coherence, dm.pre_measurement_coherence, atol=1e-8)
        np.testing.assert_allclose(sv.keep_probability, dm.keep_probability, atol=1e-8)
        np.testing.assert_allclose(sv.post_cycle_bath_polarization_z, dm.post_cycle_bath_polarization_z, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
