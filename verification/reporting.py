from __future__ import annotations

from typing import Any


def render_text_report(results: dict[str, Any]) -> str:
    lines: list[str] = []
    metadata = results["metadata"]
    lines.append("Verification summary")
    lines.append(f"Core seeds: {metadata['core_seeds']}; core sample sizes: {metadata['core_sample_sizes']}")
    lines.append(f"Higher-spin seeds: {metadata['higher_spin_seeds']}; higher-spin sample sizes: {metadata['higher_spin_sample_sizes']}")

    for suite_name, suite in results["suites"].items():
        lines.append("")
        lines.append(f"[{suite_name}]")

        deterministic = suite.get("deterministic", {})
        for scenario_name, scenario_result in deterministic.items():
            if "modes" in scenario_result and "dimensions" in scenario_result:
                lines.append(
                    f"  NV isotope {scenario_name}: "
                    f"dim={scenario_result['dimensions']['combined']}, "
                    f"H hermitian={scenario_result['hamiltonian_hermitian']}, "
                    f"max imag eig={scenario_result['max_imag_eigenvalue_part']:.6e}"
                )
                for mode_name, mode_result in scenario_result["modes"].items():
                    lines.append(
                        f"    exact ({mode_name}): n_steps={mode_result['n_steps']}, "
                        f"norm={mode_result['phi_norm']:.12f}"
                    )
                lines.append(
                    f"    faithful/reference exact delta={scenario_result['faithful_vs_reference_exact_delta']:.6e}"
                )
                continue
            for mode_name, mode_result in scenario_result.get("modes", {}).items():
                lines.append(
                    f"  exact {scenario_name} ({mode_name}): "
                    f"n_steps={mode_result['resolved']['n_steps']}, "
                    f"order={mode_result['resolved']['product_order']}, "
                    f"norm={mode_result['phi_norm']:.12f}"
                )
            diagnostics = scenario_result.get("diagnostics")
            if diagnostics:
                lines.append(
                    f"    matched-input deltas: step_only={diagnostics['step_only_exact_delta']:.6e}, "
                    f"order_only={diagnostics['order_only_exact_delta']:.6e}, "
                    f"full={diagnostics['full_correction_exact_delta']:.6e}"
                )

        stochastic = suite.get("stochastic", {})
        for scenario_name, scenario_result in stochastic.items():
            for mode_name, mode_result in scenario_result.get("modes", {}).items():
                classification = mode_result["classification"]
                largest = mode_result["sample_points"][-1]["median"]
                lines.append(
                    f"  {scenario_name} ({mode_name}): {classification['label']}; "
                    f"largest-N norm gap={largest['median_norm_gap']:.6e}; "
                    f"error improvement={classification['error_improvement_factor']:.3f}x"
                )
            diagnostics = scenario_result.get("diagnostics")
            if diagnostics:
                lines.append(
                    f"    matched-input delta={diagnostics['largest_sample_median_mean_state_delta']:.6e}, "
                    f"exact delta={diagnostics['full_correction_exact_delta']:.6e}"
                )

        suite_diagnostics = suite.get("diagnostics")
        if suite_diagnostics:
            if "trace_metric_identity" in suite_diagnostics:
                diff = suite_diagnostics["trace_metric_identity"]["max_abs_difference"]
                lines.append(f"  trace metric identity max gap: {diff:.6e}")
            if "normal_observable_denominator" in suite_diagnostics:
                audit = suite_diagnostics["normal_observable_denominator"]
                lines.append(
                    "  Simulation_normal chi-denominator audit: "
                    f"max diff={audit['max_abs_difference']:.6e}, "
                    f"max norm mismatch={audit['max_abs_norm_difference']:.6e}"
                )

    return "\n".join(lines)
