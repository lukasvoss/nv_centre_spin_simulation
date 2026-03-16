"""Manifest-driven entrypoint for the interacting-bath study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .interacting_analysis import (
    build_interacting_report,
    build_pivot_report,
    build_validity_benchmark_report,
    save_crossover_plot,
    save_interacting_report_json,
    save_interacting_report_markdown,
    save_interaction_sensitivity_plot,
    save_pivot_report_json,
    save_pivot_report_markdown,
    save_runtime_scaling_plot,
    save_screening_plot,
    save_validity_benchmark_report_json,
    save_validity_benchmark_report_markdown,
    save_validity_plot,
)
from .interacting_experiments import (
    run_cluster_solver_validity_scan,
    run_crossover_phase_scan,
    run_exact_interaction_sensitivity_scan,
    run_echo_fingerprint_screening_study,
    run_runtime_scaling_scan,
    save_interacting_experiment_json,
)
from .nonequilibrium_analysis import (
    analyze_disorder_averaged_coherence,
    analyze_multi_sequence_coherence,
    analyze_pulse_sequence_drift,
    analyze_solver_t2_bias,
    build_nonequilibrium_paper_report,
    build_nonequilibrium_report,
    save_bath_size_scaling_plot,
    save_bath_state_engineering_plot,
    save_bz_entanglement_crossover_plot,
    save_cluster_convergence_plot,
    save_coupling_strength_table,
    save_disorder_coherence_exponent_plot,
    save_entanglement_vs_cycle_plot,
    save_experimental_geometry_comparison_plot,
    save_gcce_blind_spot_plot,
    save_lambda_sensitivity_vs_bath_size_plot,
    save_measurement_conditioning_plot,
    save_multi_sequence_exponent_plot,
    save_multipartite_entanglement_plot,
    save_nonequilibrium_benchmark_plot,
    save_nonequilibrium_inference_plot,
    save_nonequilibrium_metastability_plot,
    save_nonequilibrium_paper_report_json,
    save_nonequilibrium_paper_report_markdown,
    save_nonequilibrium_parameter_table_tex,
    save_nonequilibrium_phase_plot,
    save_nonequilibrium_robustness_table_tex,
    save_nonequilibrium_robustness_plot,
    save_nonequilibrium_report_json,
    save_nonequilibrium_report_markdown,
    save_nonequilibrium_scaling_plot,
    save_null_model_entanglement_plot,
    save_nv_bath_entanglement_plot,
    save_physical_units_comparison_plot,
    save_secular_comparison_plot,
    save_sequence_drift_plot,
    save_solver_differentiation_plot,
    save_solver_t2_bias_plot,
    save_three_way_comparison_plot,
    save_trajectory_convergence_plot,
)
from .nonequilibrium_experiments import (
    run_bath_state_engineering_scan,
    run_bath_state_inference_scan,
    run_breuer_cce_benchmark,
    run_bz_entanglement_crossover,
    run_cluster_convergence_scan,
    run_disorder_averaged_coherence_scan,
    run_experimental_geometry_comparison,
    run_gcce_blind_spot_comparison,
    run_hyperpolarization_scan,
    run_measurement_conditioning_comparison,
    run_metastability_scan,
    run_multi_sequence_coherence_scan,
    run_nonequilibrium_paper_dataset,
    run_nonequilibrium_robustness_scan,
    run_nonequilibrium_scaling_scan,
    run_null_model_entanglement_scan,
    run_pulse_sequence_drift_scan,
    run_pycce_benchmark_scan,
    run_reset_rate_phase_scan,
    run_secular_comparison_scan,
    run_trajectory_convergence_scan,
    save_nonequilibrium_experiment_json,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_or_run_json_study(
    manifest: dict,
    *,
    runner,
    output_key: str = "json_out",
) -> dict:
    output_path = Path(manifest[output_key])
    if manifest.get("skip_existing", False) and output_path.exists():
        return _load_json(output_path)
    result = runner(**manifest["parameters"])
    save_nonequilibrium_experiment_json(result, output_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run manifest-driven interacting-bath studies.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to a study manifest JSON file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = _load_json(args.manifest)
    study = manifest["study"]

    if study == "interaction-crossover":
        result = run_crossover_phase_scan(**manifest["parameters"])
        save_interacting_experiment_json(result, Path(manifest["json_out"]))
        if "plot_out" in manifest:
            save_crossover_plot(result, Path(manifest["plot_out"]))
        print(f"Saved interaction crossover study to {manifest['json_out']}")
        return 0

    if study == "screening-main":
        result = run_echo_fingerprint_screening_study(**manifest["parameters"])
        save_interacting_experiment_json(result, Path(manifest["json_out"]))
        if "plot_out" in manifest:
            save_screening_plot(result, Path(manifest["plot_out"]))
        print(f"Saved screening study to {manifest['json_out']}")
        return 0

    if study == "solver-validity":
        result = run_cluster_solver_validity_scan(**manifest["parameters"])
        save_interacting_experiment_json(result, Path(manifest["json_out"]))
        if "plot_out" in manifest:
            save_validity_plot(result, Path(manifest["plot_out"]))
        print(f"Saved solver-validity study to {manifest['json_out']}")
        return 0

    if study == "interaction-sensitivity":
        result = run_exact_interaction_sensitivity_scan(**manifest["parameters"])
        save_interacting_experiment_json(result, Path(manifest["json_out"]))
        if "plot_out" in manifest:
            save_interaction_sensitivity_plot(result, Path(manifest["plot_out"]))
        print(f"Saved interaction-sensitivity study to {manifest['json_out']}")
        return 0

    if study == "runtime-scaling":
        result = run_runtime_scaling_scan(**manifest["parameters"])
        save_interacting_experiment_json(result, Path(manifest["json_out"]))
        if "plot_out" in manifest:
            save_runtime_scaling_plot(result, Path(manifest["plot_out"]))
        print(f"Saved runtime-scaling study to {manifest['json_out']}")
        return 0

    if study == "paper-report":
        crossover = _load_json(Path(manifest["crossover_json"]))
        screening = _load_json(Path(manifest["screening_json"]))
        validity = _load_json(Path(manifest["validity_json"]))
        report = build_interacting_report(crossover, screening, validity)
        save_interacting_report_json(report, Path(manifest["report_json_out"]))
        save_interacting_report_markdown(report, Path(manifest["report_md_out"]))
        if "crossover_plot_out" in manifest:
            save_crossover_plot(crossover, Path(manifest["crossover_plot_out"]))
        if "screening_plot_out" in manifest:
            save_screening_plot(screening, Path(manifest["screening_plot_out"]))
        if "validity_plot_out" in manifest:
            save_validity_plot(validity, Path(manifest["validity_plot_out"]))
        print(f"Saved interacting report to {manifest['report_md_out']}")
        return 0

    if study == "pivot-paper-report":
        validity = _load_json(Path(manifest["validity_json"]))
        sensitivity = _load_json(Path(manifest["sensitivity_json"]))
        runtime = _load_json(Path(manifest["runtime_json"]))
        report = build_pivot_report(validity, sensitivity, runtime)
        save_pivot_report_json(report, Path(manifest["report_json_out"]))
        save_pivot_report_markdown(report, Path(manifest["report_md_out"]))
        if "sensitivity_plot_out" in manifest:
            save_interaction_sensitivity_plot(sensitivity, Path(manifest["sensitivity_plot_out"]))
        if "runtime_plot_out" in manifest:
            save_runtime_scaling_plot(runtime, Path(manifest["runtime_plot_out"]))
        if "validity_plot_out" in manifest:
            save_validity_plot(validity, Path(manifest["validity_plot_out"]))
        print(f"Saved pivot report to {manifest['report_md_out']}")
        return 0

    if study == "validity-benchmark-report":
        validity = _load_json(Path(manifest["validity_json"]))
        runtime = _load_json(Path(manifest["runtime_json"]))
        report = build_validity_benchmark_report(validity, runtime)
        save_validity_benchmark_report_json(report, Path(manifest["report_json_out"]))
        save_validity_benchmark_report_markdown(report, Path(manifest["report_md_out"]))
        if "validity_plot_out" in manifest:
            save_validity_plot(validity, Path(manifest["validity_plot_out"]))
        if "runtime_plot_out" in manifest:
            save_runtime_scaling_plot(runtime, Path(manifest["runtime_plot_out"]))
        print(f"Saved validity benchmark report to {manifest['report_md_out']}")
        return 0

    if study == "nonequilibrium-metastability":
        result = _load_or_run_json_study(manifest, runner=run_metastability_scan)
        if "plot_out" in manifest:
            save_nonequilibrium_metastability_plot(result, Path(manifest["plot_out"]))
        print(f"Saved nonequilibrium metastability study to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-reset-phase":
        result = _load_or_run_json_study(manifest, runner=run_reset_rate_phase_scan)
        if "plot_out" in manifest:
            save_nonequilibrium_phase_plot(result, Path(manifest["plot_out"]))
        print(f"Saved nonequilibrium reset phase study to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-hyperpolarization":
        result = _load_or_run_json_study(manifest, runner=run_hyperpolarization_scan)
        print(f"Saved nonequilibrium hyperpolarization study to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-benchmark":
        result = _load_or_run_json_study(manifest, runner=run_breuer_cce_benchmark)
        if "plot_out" in manifest:
            save_nonequilibrium_benchmark_plot(result, Path(manifest["plot_out"]))
        print(f"Saved nonequilibrium benchmark to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-inference":
        result = _load_or_run_json_study(manifest, runner=run_bath_state_inference_scan)
        print(f"Saved nonequilibrium inference study to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-robustness":
        result = _load_or_run_json_study(manifest, runner=run_nonequilibrium_robustness_scan)
        if "plot_out" in manifest:
            save_nonequilibrium_robustness_plot(result, Path(manifest["plot_out"]))
        print(f"Saved nonequilibrium robustness study to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-paper-dataset":
        result = _load_or_run_json_study(manifest, runner=run_nonequilibrium_paper_dataset)
        print(f"Saved nonequilibrium paper dataset to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-scaling":
        result = _load_or_run_json_study(manifest, runner=run_nonequilibrium_scaling_scan)
        if "plot_out" in manifest:
            save_nonequilibrium_scaling_plot(result, Path(manifest["plot_out"]))
        print(f"Saved nonequilibrium scaling scan to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-report":
        metastability = _load_json(Path(manifest["metastability_json"]))
        benchmark = _load_json(Path(manifest["benchmark_json"]))
        inference = _load_json(Path(manifest["inference_json"]))
        robustness = _load_json(Path(manifest["robustness_json"])) if "robustness_json" in manifest else None
        report = build_nonequilibrium_report(metastability, benchmark, inference, robustness)
        save_nonequilibrium_report_json(report, Path(manifest["report_json_out"]))
        save_nonequilibrium_report_markdown(report, Path(manifest["report_md_out"]))
        if "metastability_plot_out" in manifest:
            save_nonequilibrium_metastability_plot(metastability, Path(manifest["metastability_plot_out"]))
        if "benchmark_plot_out" in manifest:
            save_nonequilibrium_benchmark_plot(benchmark, Path(manifest["benchmark_plot_out"]))
        if "phase_plot_out" in manifest:
            phase_scan = _load_json(Path(manifest["phase_json"]))
            save_nonequilibrium_phase_plot(phase_scan, Path(manifest["phase_plot_out"]))
        if robustness is not None and "robustness_plot_out" in manifest:
            save_nonequilibrium_robustness_plot(robustness, Path(manifest["robustness_plot_out"]))
        print(f"Saved nonequilibrium report to {manifest['report_md_out']}")
        return 0

    if study == "nonequilibrium-paper-report":
        dataset = _load_json(Path(manifest["dataset_json"]))
        scaling = _load_json(Path(manifest["scaling_json"]))
        report_json_out = Path(manifest["report_json_out"])
        report_md_out = Path(manifest["report_md_out"])
        if manifest.get("skip_existing", False) and report_json_out.exists() and report_md_out.exists():
            report = _load_json(report_json_out)
        else:
            report = build_nonequilibrium_paper_report(dataset, scaling)
            save_nonequilibrium_paper_report_json(report, report_json_out)
            save_nonequilibrium_paper_report_markdown(report, report_md_out)

        main_slice_label = report["summary"]["main_slice_label"]
        core_slice_results = dataset["core_robustness_scan"]["slice_results"]
        main_slice = next(
            (slice_result for slice_result in core_slice_results if slice_result["label"] == main_slice_label),
            core_slice_results[0],
        )
        if "metastability_plot_out" in manifest:
            save_nonequilibrium_metastability_plot(main_slice["metastability_scan"], Path(manifest["metastability_plot_out"]))
        if "benchmark_plot_out" in manifest:
            save_nonequilibrium_benchmark_plot(main_slice["benchmark_scan"], Path(manifest["benchmark_plot_out"]))
        if "inference_plot_out" in manifest and main_slice["inference_scan"] is not None:
            save_nonequilibrium_inference_plot(main_slice["inference_scan"], Path(manifest["inference_plot_out"]))
        if "robustness_plot_out" in manifest:
            save_nonequilibrium_robustness_plot(dataset["core_robustness_scan"], Path(manifest["robustness_plot_out"]))
        if "scaling_plot_out" in manifest:
            save_nonequilibrium_scaling_plot(scaling, Path(manifest["scaling_plot_out"]))
        if "parameter_table_out" in manifest:
            save_nonequilibrium_parameter_table_tex(report, Path(manifest["parameter_table_out"]))
        if "robustness_table_out" in manifest:
            save_nonequilibrium_robustness_table_tex(report, Path(manifest["robustness_table_out"]))
        print(f"Saved nonequilibrium paper report to {manifest['report_md_out']}")
        return 0

    if study == "nonequilibrium-pulse-sequence-drift":
        result = _load_or_run_json_study(manifest, runner=run_pulse_sequence_drift_scan)
        if "plot_out" in manifest:
            save_sequence_drift_plot(result, Path(manifest["plot_out"]))
        print(f"Saved pulse-sequence drift scan to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-disorder-coherence":
        result = _load_or_run_json_study(manifest, runner=run_disorder_averaged_coherence_scan)
        analysis = analyze_disorder_averaged_coherence(result)
        if "plot_out" in manifest:
            save_disorder_coherence_exponent_plot(analysis, Path(manifest["plot_out"]))
        if "solver_differentiation_plot_out" in manifest:
            save_solver_differentiation_plot(analysis, Path(manifest["solver_differentiation_plot_out"]))
        if "lambda_sensitivity_plot_out" in manifest:
            save_lambda_sensitivity_vs_bath_size_plot(analysis, Path(manifest["lambda_sensitivity_plot_out"]))
        if "physical_units_plot_out" in manifest:
            save_physical_units_comparison_plot(analysis, Path(manifest["physical_units_plot_out"]))
        if "coupling_table_out" in manifest:
            save_coupling_strength_table(Path(manifest["coupling_table_out"]))
        if "solver_t2_bias_plot_out" in manifest:
            save_solver_t2_bias_plot(analysis, Path(manifest["solver_t2_bias_plot_out"]))
        print(f"Saved disorder-averaged coherence scan to {manifest['json_out']}")
        return 0

    if study == "nonequilibrium-bath-size-scaling":
        metastability = _load_json(Path(manifest["metastability_json"]))
        coherence = _load_json(Path(manifest["coherence_json"]))
        coherence_analysis = analyze_disorder_averaged_coherence(coherence)
        if "scaling_plot_out" in manifest:
            save_bath_size_scaling_plot(metastability, coherence_analysis, Path(manifest["scaling_plot_out"]))
        if "nv_bath_entanglement_plot_out" in manifest:
            save_nv_bath_entanglement_plot(metastability, Path(manifest["nv_bath_entanglement_plot_out"]))
        print(f"Saved bath size scaling analysis.")
        return 0

    if study == "trajectory-convergence":
        result = _load_or_run_json_study(manifest, runner=run_trajectory_convergence_scan)
        if "plot_out" in manifest:
            save_trajectory_convergence_plot(result, Path(manifest["plot_out"]))
        print(f"Saved trajectory convergence study to {manifest['json_out']}")
        return 0

    if study == "null-model-entanglement":
        result = _load_or_run_json_study(manifest, runner=run_null_model_entanglement_scan)
        if "plot_out" in manifest:
            save_null_model_entanglement_plot(result, Path(manifest["plot_out"]))
        print(f"Saved null-model entanglement study to {manifest['json_out']}")
        return 0

    if study == "cluster-convergence":
        result = _load_or_run_json_study(manifest, runner=run_cluster_convergence_scan)
        if "plot_out" in manifest:
            save_cluster_convergence_plot(result, Path(manifest["plot_out"]))
        print(f"Saved cluster convergence study to {manifest['json_out']}")
        return 0

    if study == "multi-sequence-coherence":
        result = _load_or_run_json_study(manifest, runner=run_multi_sequence_coherence_scan)
        analysis = analyze_multi_sequence_coherence(result)
        if "plot_out" in manifest:
            save_multi_sequence_exponent_plot(analysis, Path(manifest["plot_out"]))
        print(f"Saved multi-sequence coherence study to {manifest['json_out']}")
        return 0

    if study == "pycce-benchmark":
        result = _load_or_run_json_study(manifest, runner=run_pycce_benchmark_scan)
        if "plot_out" in manifest:
            save_three_way_comparison_plot(result, Path(manifest["plot_out"]))
        print(f"Saved PyCCE benchmark to {manifest['json_out']}")
        return 0

    if study == "secular-comparison":
        result = _load_or_run_json_study(manifest, runner=run_secular_comparison_scan)
        if "plot_out" in manifest:
            save_secular_comparison_plot(result, Path(manifest["plot_out"]))
        print(f"Saved secular comparison study to {manifest['json_out']}")
        return 0

    if study == "gcce-blind-spot":
        result = _load_or_run_json_study(manifest, runner=run_gcce_blind_spot_comparison)
        if "plot_out" in manifest:
            save_gcce_blind_spot_plot(result, Path(manifest["plot_out"]))
        print(f"Saved gCCE blind spot comparison to {manifest['json_out']}")
        return 0

    if study == "measurement-conditioning":
        result = _load_or_run_json_study(manifest, runner=run_measurement_conditioning_comparison)
        if "plot_out" in manifest:
            save_measurement_conditioning_plot(result, Path(manifest["plot_out"]))
        print(f"Saved measurement conditioning comparison to {manifest['json_out']}")
        return 0

    if study == "bath-state-engineering":
        result = _load_or_run_json_study(manifest, runner=run_bath_state_engineering_scan)
        if "plot_out" in manifest:
            save_bath_state_engineering_plot(result, Path(manifest["plot_out"]))
        print(f"Saved bath state engineering scan to {manifest['json_out']}")
        return 0

    if study == "bz-entanglement-crossover":
        result = _load_or_run_json_study(manifest, runner=run_bz_entanglement_crossover)
        if "plot_out" in manifest:
            save_bz_entanglement_crossover_plot(result, Path(manifest["plot_out"]))
        print(f"Saved B_z entanglement crossover study to {manifest['json_out']}")
        return 0

    if study == "experimental-geometry":
        result = _load_or_run_json_study(manifest, runner=run_experimental_geometry_comparison)
        if "plot_out" in manifest:
            save_experimental_geometry_comparison_plot(result, Path(manifest["plot_out"]))
        print(f"Saved experimental geometry comparison to {manifest['json_out']}")
        return 0

    raise ValueError(f"Unsupported study type {study!r}.")


if __name__ == "__main__":
    raise SystemExit(main())
