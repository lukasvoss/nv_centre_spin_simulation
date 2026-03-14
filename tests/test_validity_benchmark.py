from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nvcentre_spin_simulation.interacting_analysis import (
    build_validity_benchmark_report,
    save_validity_benchmark_report_json,
    save_validity_benchmark_report_markdown,
    save_validity_plot,
)
from nvcentre_spin_simulation.interacting_experiments import run_cluster_solver_validity_scan, run_runtime_scaling_scan


class ValidityBenchmarkTests(unittest.TestCase):

    def test_benchmark_report_supports_cluster_size_three(self) -> None:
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
            cluster_sizes=[1, 2, 3],
            solvers=["jump", "mean_field"],
            workers=1,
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
            cluster_sizes=[1, 2, 3],
            solvers=["jump"],
            workers=1,
        )
        report = build_validity_benchmark_report(validity, runtime)
        self.assertIn("benchmark", report)
        self.assertEqual(report["benchmark"]["exact_case_count"], 1)
        self.assertTrue(
            any(row["cluster_max_size"] == 3 for row in report["benchmark"]["category_rows"]),
        )

        temp_dir = Path(tempfile.mkdtemp(prefix="validity_benchmark_test_"))
        json_path = temp_dir / "validity-benchmark-report.json"
        md_path = temp_dir / "validity-benchmark-report.md"
        plot_path = temp_dir / "validity-benchmark-plot.png"

        save_validity_benchmark_report_json(report, json_path)
        save_validity_benchmark_report_markdown(report, md_path)
        save_validity_plot(validity, plot_path)

        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        self.assertTrue(plot_path.exists())
        self.assertIn("Validity Benchmark Report", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
