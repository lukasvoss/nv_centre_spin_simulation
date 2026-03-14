from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nvcentre_spin_simulation.interacting_analysis import (
    build_pivot_report,
    save_pivot_report_json,
    save_pivot_report_markdown,
)
from nvcentre_spin_simulation.interacting_experiments import (
    run_cluster_solver_validity_scan,
    run_exact_interaction_sensitivity_scan,
    run_runtime_scaling_scan,
)


class PivotReportTests(unittest.TestCase):

    def test_exact_interaction_sensitivity_scan_returns_records(self) -> None:
        result = run_exact_interaction_sensitivity_scan(
            n_bath_values=[2],
            bath_seeds=[0],
            sequences=["hahn"],
            lambda_values=[0.0, 5.0],
            r_min=5.0,
            r_max=6.0,
            dt=0.05,
            t_max=0.2,
        )
        self.assertEqual(result["study"], "exact-interaction-sensitivity-scan")
        self.assertEqual(len(result["records"]), 2)
        self.assertGreaterEqual(result["records"][1]["sensitivity"]["max_real_coherence_gap_to_lambda0"], 0.0)

    def test_runtime_scaling_scan_reports_positive_runtime(self) -> None:
        result = run_runtime_scaling_scan(
            n_bath_values=[2],
            bath_seed=0,
            sequences=["hahn"],
            sample_count=2,
            r_min=5.0,
            r_max=6.0,
            lambda_bb=5.0,
            dt=0.05,
            t_max=0.2,
            cluster_sizes=[1, 2],
            solvers=["jump"],
            workers=1,
        )
        self.assertEqual(result["study"], "runtime-scaling-scan")
        self.assertTrue(all(record["runtime_seconds"] > 0.0 for record in result["records"]))

    def test_pivot_report_can_be_built_and_saved(self) -> None:
        validity = run_cluster_solver_validity_scan(
            n_bath_values=[2],
            bath_seeds=[0],
            sequences=["hahn"],
            sample_counts=[2],
            r_min=5.0,
            r_max=6.0,
            lambda_bb=5.0,
            dt=0.05,
            t_max=0.2,
            cluster_sizes=[1, 2],
            solvers=["jump"],
            workers=1,
        )
        sensitivity = run_exact_interaction_sensitivity_scan(
            n_bath_values=[2],
            bath_seeds=[0],
            sequences=["hahn"],
            lambda_values=[0.0, 5.0],
            r_min=5.0,
            r_max=6.0,
            dt=0.05,
            t_max=0.2,
        )
        runtime = run_runtime_scaling_scan(
            n_bath_values=[2],
            bath_seed=0,
            sequences=["hahn"],
            sample_count=2,
            r_min=5.0,
            r_max=6.0,
            lambda_bb=5.0,
            dt=0.05,
            t_max=0.2,
            cluster_sizes=[1, 2],
            solvers=["jump"],
            workers=1,
        )

        report = build_pivot_report(validity, sensitivity, runtime)
        self.assertIn("summary", report)
        self.assertIn("gates", report["summary"])

        temp_dir = Path(tempfile.mkdtemp(prefix="pivot_report_test_"))
        json_path = temp_dir / "pivot-report.json"
        md_path = temp_dir / "pivot-report.md"
        save_pivot_report_json(report, json_path)
        save_pivot_report_markdown(report, md_path)

        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        self.assertIn("Interacting-Bath Crossover And Validity Report", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

