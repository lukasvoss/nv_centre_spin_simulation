"""Tests for disorder-aware Ramsey scans and paper-facing analysis."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nvcentre_spin_simulation.bath_exact import propagate_exact_bath_observables
from nvcentre_spin_simulation.bath_experiments import run_ramsey_disorder_scan, run_solver_validity_scan
from nvcentre_spin_simulation.nv_bath_model import build_nv_bath_model, build_nv_initial_state
from nvcentre_spin_simulation.paper_analysis import (
    build_paper_report,
    save_paper_report_json,
    save_paper_report_markdown,
)


class PaperAnalysisTests(unittest.TestCase):

    def test_ramsey_initial_state_is_normalized(self) -> None:
        state = build_nv_initial_state("ramsey-0-1")
        self.assertAlmostEqual(float(np.linalg.norm(state)), 1.0, places=12)
        self.assertAlmostEqual(float(abs(state[0])), 0.0, places=12)
        self.assertAlmostEqual(float(abs(state[1])), 1.0 / np.sqrt(2.0), places=12)
        self.assertAlmostEqual(float(abs(state[2])), 1.0 / np.sqrt(2.0), places=12)

    def test_exact_two_bath_spin_ramsey_propagation_preserves_norm(self) -> None:
        model = build_nv_bath_model(2, 5.0, 5.01, seed=1, dt=1e-2, t_max=0.3, nv_state="ramsey-0-1")
        exact = propagate_exact_bath_observables(model)

        self.assertAlmostEqual(exact.final_state_norm, 1.0, places=10)
        self.assertEqual(len(exact.times), model.n_steps + 1)
        self.assertAlmostEqual(float(exact.coherence_0m1[0]), 0.5, places=12)

    def test_ramsey_disorder_scan_is_reproducible(self) -> None:
        kwargs = dict(
            n_bath_values=[2],
            bath_seeds=[0, 1],
            n_samples=16,
            r_min=5.0,
            r_max=8.0,
            t_max=0.2,
        )
        first = run_ramsey_disorder_scan(**kwargs)
        second = run_ramsey_disorder_scan(**kwargs)

        self.assertEqual(first, second)

    def test_strong_case_has_larger_solver_gap_than_diffuse_case(self) -> None:
        strong = run_solver_validity_scan(
            n_bath_values=[2],
            bath_seeds=[1],
            jump_samples=64,
            mean_field_samples=64,
            r_min=3.0,
            r_max=3.01,
            t_max=0.5,
        )
        weak = run_solver_validity_scan(
            n_bath_values=[6],
            bath_seeds=[0],
            jump_samples=64,
            mean_field_samples=64,
            r_min=18.0,
            r_max=22.0,
            t_max=0.3,
        )

        strong_gap = strong["realizations"][0]["comparison"]["coherence_rmse"]
        weak_gap = weak["realizations"][0]["comparison"]["coherence_rmse"]
        self.assertGreater(strong_gap, weak_gap * 1e5)

    def test_jump_exact_error_decreases_with_more_samples(self) -> None:
        low = run_solver_validity_scan(
            n_bath_values=[2],
            bath_seeds=[1],
            jump_samples=64,
            mean_field_samples=64,
            r_min=3.0,
            r_max=3.01,
            t_max=0.5,
        )
        high = run_solver_validity_scan(
            n_bath_values=[2],
            bath_seeds=[1],
            jump_samples=256,
            mean_field_samples=256,
            r_min=3.0,
            r_max=3.01,
            t_max=0.5,
        )

        low_error = low["realizations"][0]["exact"]["jump_coherence_rmse"]
        high_error = high["realizations"][0]["exact"]["jump_coherence_rmse"]
        self.assertLess(high_error, 0.5 * low_error)

    def test_paper_report_can_be_built_and_saved(self) -> None:
        ramsey = run_ramsey_disorder_scan(
            n_bath_values=[2, 4],
            bath_seeds=[0, 1],
            n_samples=8,
            r_min=3.0,
            r_max=8.0,
            t_max=0.2,
        )
        validity = run_solver_validity_scan(
            n_bath_values=[1, 2],
            bath_seeds=[0],
            jump_samples=8,
            mean_field_samples=8,
            r_min=3.0,
            r_max=8.0,
            t_max=0.2,
        )

        report = build_paper_report(ramsey, validity)
        self.assertIn("summary", report)
        self.assertIn("correlations", report)
        self.assertIn("solver_validity", report)

        temp_dir = Path(tempfile.mkdtemp(prefix="paper_report_test_"))
        json_path = temp_dir / "paper-report.json"
        md_path = temp_dir / "paper-report.md"
        save_paper_report_json(report, json_path)
        save_paper_report_markdown(report, md_path)

        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        self.assertIn("Disorder-Aware NV Bath Screening Report", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
