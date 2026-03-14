from __future__ import annotations

import tomllib
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class RepoWorkflowTests(unittest.TestCase):
    def test_required_workflow_files_exist(self) -> None:
        required_paths = [
            REPO_ROOT / "AGENTS.md",
            REPO_ROOT / ".codex" / "config.toml",
            REPO_ROOT / "docs" / "implementation-worklog.md",
            REPO_ROOT / "learning.md",
            REPO_ROOT / "docs" / "novelty-matrix.md",
            REPO_ROOT / "docs" / "interacting-bath-paper-scope.md",
            REPO_ROOT / "docs" / "figure-spec.md",
            REPO_ROOT / "docs" / "cce-positioning.md",
            REPO_ROOT / "docs" / "nonequilibrium-platform-scope.md",
            REPO_ROOT / "docs" / "nonequilibrium-novelty-refresh.md",
            REPO_ROOT / "docs" / "nonequilibrium-supplement-plan.md",
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / ".github" / "workflows" / "python-ci.yml",
            REPO_ROOT / "experiments" / "manifests" / "interaction-crossover.json",
            REPO_ROOT / "experiments" / "manifests" / "screening-main.json",
            REPO_ROOT / "experiments" / "manifests" / "solver-validity.json",
            REPO_ROOT / "experiments" / "manifests" / "interaction-sensitivity.json",
            REPO_ROOT / "experiments" / "manifests" / "runtime-scaling.json",
            REPO_ROOT / "experiments" / "manifests" / "pivot-paper-report.json",
            REPO_ROOT / "experiments" / "manifests" / "validity-benchmark.json",
            REPO_ROOT / "experiments" / "manifests" / "validity-benchmark-report.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-metastability.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-reset-phase.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-benchmark.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-inference.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-robustness.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-report.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-paper-dataset.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-scaling.json",
            REPO_ROOT / "experiments" / "manifests" / "nonequilibrium-paper-report.json",
            REPO_ROOT / "paper" / "main.tex",
            REPO_ROOT / "paper" / "README.md",
        ]
        for path in required_paths:
            with self.subTest(path=path):
                self.assertTrue(path.exists(), msg=f"Missing required repo workflow file: {path}")

    def test_agents_contains_workflow_guardrails(self) -> None:
        content = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("## Workflow Guardrails For Future Sessions", content)
        self.assertIn("docs/implementation-worklog.md", content)
        self.assertIn("learning.md", content)
        self.assertIn("literature/Breuer 2004 - Exact quantum jump approch.pdf", content)

    def test_worklog_contains_stabilization_audit_and_template(self) -> None:
        content = (REPO_ROOT / "docs" / "implementation-worklog.md").read_text(encoding="utf-8")
        self.assertIn("## Step 2026-03-11: Workflow Guardrails And Stabilization Audit", content)
        self.assertIn("NV-nitrogen model code has been added locally.", content)
        self.assertIn("CI is still missing at the start of this step.", content)
        self.assertIn("## Template For The Next Step", content)
        for heading in [
            "### Step Title",
            "### Date",
            "### Goal",
            "### Relevant literature",
            "### Current repo context",
            "### Plan",
            "### Implementation progress",
            "### Validation",
            "### Open issues / follow-ups",
        ]:
            self.assertIn(heading, content)

    def test_learning_log_contains_initial_entry(self) -> None:
        content = (REPO_ROOT / "learning.md").read_text(encoding="utf-8")
        self.assertIn("## Entry 2026-03-11", content)
        self.assertIn("before the repository had a mandatory planning workflow", content)
        self.assertIn("### Rule for next time", content)

    def test_pyproject_declares_core_dependencies(self) -> None:
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(data["project"]["requires-python"], ">=3.11")
        dependencies = set(data["project"]["dependencies"])
        self.assertTrue({"numpy", "scipy", "matplotlib"}.issubset(dependencies))

    def test_ci_runs_required_checks(self) -> None:
        content = (REPO_ROOT / ".github" / "workflows" / "python-ci.yml").read_text(encoding="utf-8")
        self.assertIn("python3 -m unittest discover -s tests -v", content)
        self.assertIn("--benchmark nv-nitrogen", content)
        self.assertIn("--benchmark nv-bath", content)
        self.assertIn("--benchmark nv-bath-ramsey-scan", content)
        self.assertIn("--benchmark nv-bath-validity-scan", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.paper_analysis", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-crossover.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-screening.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-validity.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-paper-report.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-sensitivity.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-runtime.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-pivot-report.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-validity-benchmark.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-validity-benchmark-report.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-metastability.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-reset-phase.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-benchmark.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-inference.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-robustness.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-report.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-paper-dataset.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-scaling.json", content)
        self.assertIn("python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-paper-report.json", content)
        self.assertIn(".codex/config.toml", content)
        self.assertIn("docs/implementation-worklog.md", content)
        self.assertIn("learning.md", content)

    def test_interacting_paper_docs_and_manifests_exist(self) -> None:
        novelty = (REPO_ROOT / "docs" / "novelty-matrix.md").read_text(encoding="utf-8")
        scope = (REPO_ROOT / "docs" / "interacting-bath-paper-scope.md").read_text(encoding="utf-8")
        figure_spec = (REPO_ROOT / "docs" / "figure-spec.md").read_text(encoding="utf-8")
        cce_positioning = (REPO_ROOT / "docs" / "cce-positioning.md").read_text(encoding="utf-8")
        nonequilibrium_scope = (REPO_ROOT / "docs" / "nonequilibrium-platform-scope.md").read_text(encoding="utf-8")
        novelty_refresh = (REPO_ROOT / "docs" / "nonequilibrium-novelty-refresh.md").read_text(encoding="utf-8")
        supplement_plan = (REPO_ROOT / "docs" / "nonequilibrium-supplement-plan.md").read_text(encoding="utf-8")
        self.assertIn("Microscopic pre-screening of NV centers", novelty)
        self.assertIn("cluster-product Breuer solver", scope)
        self.assertIn("Figure 5: Solver Validity And Cluster Ablation", figure_spec)
        self.assertIn("What we should not claim", cce_positioning)
        self.assertIn("validity limits and practical tradeoffs", cce_positioning)
        self.assertIn("repeated NV interrogation", nonequilibrium_scope)
        self.assertIn("metastability scan", nonequilibrium_scope)
        self.assertIn("localized dilute interacting", novelty_refresh)
        self.assertIn("Exact quantum jump", novelty_refresh)
        self.assertIn("Supplement sections", supplement_plan)
        self.assertIn("larger-bath approximate-only extension", supplement_plan)

        main_tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        self.assertIn("revtex4-2", main_tex)
        self.assertIn("\\input{sections/results}", main_tex)

    def test_project_local_codex_mcp_config_exists(self) -> None:
        content = (REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8")
        self.assertIn("[mcp_servers.arxiv]", content)
        self.assertIn('command = "uvx"', content)
        self.assertIn("arxiv-mcp-server==0.3.2", content)
        self.assertIn("--storage-path", content)
        self.assertIn(".codex/arxiv-papers", content)
        for tool_name in ["search_papers", "download_paper", "list_papers", "read_paper"]:
            self.assertIn(tool_name, content)


if __name__ == "__main__":
    unittest.main()
