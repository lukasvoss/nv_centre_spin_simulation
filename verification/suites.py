from __future__ import annotations

from typing import Any

import numpy as np

from .engines import exact_result, run_stochastic_batch
from .metrics import classify_convergence, summarize_seed_batches, trace_metric
from .models import (
    PRODUCT_ORDER_PSI_CHI,
    build_nv_model,
    kron_state,
    matlab_step_count,
    reference_step_count,
)
from .scenarios import ResolvedScenario, ScenarioSpec, core_scenarios, higher_spin_scenarios

CORE_SAMPLE_SIZES = [32, 128, 512, 2048]
CORE_SEEDS = list(range(8))
HIGHER_SPIN_SAMPLE_SIZES = [16, 64, 256, 1024]
HIGHER_SPIN_SEEDS = list(range(6))


def _resolved_summary(scenario: ResolvedScenario) -> dict[str, Any]:
    return {
        "source_script": scenario.source_script,
        "algorithm": scenario.algorithm,
        "dt": scenario.dt,
        "t_max": scenario.t_max,
        "n_steps": scenario.n_steps,
        "product_order": scenario.product_order,
        "mode": scenario.mode,
        "notes": scenario.notes,
    }


def _run_seed_batch(scenario: ResolvedScenario, exact_phi: np.ndarray, *, n_samples: int, seed: int) -> tuple[dict[str, Any], np.ndarray]:
    rng = np.random.default_rng(seed)
    psi, chi, phi_matrix, phi_norms = run_stochastic_batch(scenario, n_samples=n_samples, rng=rng)
    mean_phi = phi_matrix.mean(axis=1)
    mean_norm = float(np.linalg.norm(mean_phi))
    mean_trace = trace_metric(mean_phi)
    batch = {
        "seed": seed,
        "sample_mean_norm": mean_norm,
        "sample_mean_trace": mean_trace,
        "state_error": float(np.linalg.norm(mean_phi - exact_phi)),
        "norm_gap": abs(mean_norm - 1.0),
        "trace_norm_identity_gap": abs(mean_trace - mean_norm**2),
        "psi_norm_mean": float(np.mean(np.linalg.norm(psi, axis=0))),
        "psi_norm_min": float(np.min(np.linalg.norm(psi, axis=0))),
        "psi_norm_max": float(np.max(np.linalg.norm(psi, axis=0))),
        "chi_norm_mean": float(np.mean(np.linalg.norm(chi, axis=0))),
        "chi_norm_min": float(np.min(np.linalg.norm(chi, axis=0))),
        "chi_norm_max": float(np.max(np.linalg.norm(chi, axis=0))),
        "phi_norm_mean": float(np.mean(phi_norms)),
        "phi_norm_min": float(np.min(phi_norms)),
        "phi_norm_max": float(np.max(phi_norms)),
    }
    return batch, mean_phi


def _exact_phi(scenario: ResolvedScenario) -> np.ndarray:
    return exact_result(scenario).phi


def _run_stochastic_mode(spec: ScenarioSpec, mode: str, *, sample_sizes: list[int], seeds: list[int], norm_tolerance: float) -> dict[str, Any]:
    resolved = spec.resolve(mode)
    exact_phi = _exact_phi(resolved)
    sample_points: list[dict[str, Any]] = []

    for n_samples in sample_sizes:
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            batch, _ = _run_seed_batch(resolved, exact_phi, n_samples=n_samples, seed=seed)
            per_seed.append(batch)
        sample_points.append(
            {
                "n_samples": n_samples,
                "per_seed": per_seed,
                "median": summarize_seed_batches(per_seed),
            }
        )

    return {
        "resolved": _resolved_summary(resolved),
        "exact_phi_norm": float(np.linalg.norm(exact_phi)),
        "sample_points": sample_points,
        "classification": classify_convergence(sample_points, norm_tolerance=norm_tolerance),
    }


def _exact_diagnostics(spec: ScenarioSpec) -> dict[str, float]:
    faithful = spec.resolve("faithful")
    step_corrected = spec.step_corrected_variant()
    order_corrected = spec.order_corrected_variant()
    fully_corrected = spec.corrected_script_variant()

    faithful_phi = _exact_phi(faithful)
    step_phi = _exact_phi(step_corrected)
    order_phi = _exact_phi(order_corrected)
    corrected_phi = _exact_phi(fully_corrected)

    return {
        "step_only_exact_delta": float(np.linalg.norm(faithful_phi - step_phi)),
        "order_only_exact_delta": float(np.linalg.norm(faithful_phi - order_phi)),
        "full_correction_exact_delta": float(np.linalg.norm(faithful_phi - corrected_phi)),
    }


def _matched_input_stochastic_delta(spec: ScenarioSpec, *, largest_n: int, seeds: list[int]) -> dict[str, float]:
    faithful = spec.resolve("faithful")
    corrected = spec.corrected_script_variant()
    faithful_exact = _exact_phi(faithful)
    corrected_exact = _exact_phi(corrected)

    state_deltas: list[float] = []
    norm_deltas: list[float] = []
    for seed in seeds:
        _, faithful_mean = _run_seed_batch(faithful, faithful_exact, n_samples=largest_n, seed=seed)
        _, corrected_mean = _run_seed_batch(corrected, corrected_exact, n_samples=largest_n, seed=seed)
        state_deltas.append(float(np.linalg.norm(faithful_mean - corrected_mean)))
        norm_deltas.append(abs(float(np.linalg.norm(faithful_mean)) - float(np.linalg.norm(corrected_mean))))

    exact_diags = _exact_diagnostics(spec)
    return {
        "largest_sample_median_mean_state_delta": float(np.median(state_deltas)),
        "largest_sample_median_norm_delta": float(np.median(norm_deltas)),
        **exact_diags,
    }


def _run_exact_modes(spec: ScenarioSpec, modes: list[str]) -> dict[str, Any]:
    mode_results: dict[str, Any] = {}
    for mode in modes:
        resolved = spec.resolve(mode)
        exact = exact_result(resolved)
        mode_results[mode] = {
            "resolved": _resolved_summary(resolved),
            "phi_norm": exact.phi_norm,
            "phi_trace": trace_metric(exact.phi),
        }
    return {
        "modes": mode_results,
        "diagnostics": _exact_diagnostics(spec),
    }


def _run_core_suite(modes: list[str]) -> dict[str, Any]:
    specs = {spec.name: spec for spec in core_scenarios()}
    deterministic = {
        "test_unitary": _run_exact_modes(specs["test_unitary"], modes),
    }
    stochastic = {}
    for name in ("test_jumps", "simulation_normal", "simulation_meanfield"):
        spec = specs[name]
        mode_results = {}
        for mode in modes:
            mode_results[mode] = _run_stochastic_mode(
                spec,
                mode,
                sample_sizes=CORE_SAMPLE_SIZES,
                seeds=CORE_SEEDS,
                norm_tolerance=5e-2,
            )
        stochastic[name] = {
            "modes": mode_results,
            "diagnostics": _matched_input_stochastic_delta(spec, largest_n=CORE_SAMPLE_SIZES[-1], seeds=CORE_SEEDS),
        }

    diagnostics = {
        "trace_metric_identity": {
            "statement": "For any vector Phi, trace(Phi Phi^dagger) equals ||Phi||^2.",
            "max_abs_difference": 0.0,
        },
        "normal_observable_denominator": _audit_simulation_normal_denominator(specs["simulation_normal"]),
        "script_mismatch_summary": {
            "simulation_normal_vs_test_jumps": {
                "same_initial_chi": bool(np.allclose(specs["simulation_normal"].initial_chi, specs["test_jumps"].initial_chi)),
                "same_t_max": specs["simulation_normal"].t_max == specs["test_jumps"].t_max,
            },
            "simulation_meanfield_vs_test_jumps": {
                "same_faithful_product_order": specs["simulation_meanfield"].faithful_order == specs["test_jumps"].faithful_order,
            },
        },
    }
    return {"deterministic": deterministic, "stochastic": stochastic, "diagnostics": diagnostics}


def _run_higher_spin_suite(modes: list[str]) -> dict[str, Any]:
    specs = {spec.name: spec for spec in higher_spin_scenarios()}
    deterministic = {
        "variable_dimensions_unitary": _run_exact_modes(specs["variable_dimensions_unitary"], modes),
    }
    stochastic = {}
    for name in ("variable_dimensions_jumps", "variable_dimensions_meanfield"):
        spec = specs[name]
        mode_results = {}
        for mode in modes:
            mode_results[mode] = _run_stochastic_mode(
                spec,
                mode,
                sample_sizes=HIGHER_SPIN_SAMPLE_SIZES,
                seeds=HIGHER_SPIN_SEEDS,
                norm_tolerance=1e-1,
            )
        stochastic[name] = {
            "modes": mode_results,
            "diagnostics": _matched_input_stochastic_delta(
                spec,
                largest_n=HIGHER_SPIN_SAMPLE_SIZES[-1],
                seeds=HIGHER_SPIN_SEEDS,
            ),
        }

    return {
        "deterministic": deterministic,
        "stochastic": stochastic,
        "diagnostics": {
            "trace_metric_identity": {
                "statement": "For any vector Phi, trace(Phi Phi^dagger) equals ||Phi||^2.",
                "max_abs_difference": 0.0,
            }
        },
    }


def _run_nv_suite(modes: list[str]) -> dict[str, Any]:
    isotopes = {}
    for isotope in (14, 15):
        model = build_nv_model(isotope)
        phi0 = kron_state(model.initial_psi, model.initial_chi, order=PRODUCT_ORDER_PSI_CHI)
        faithful_steps = matlab_step_count(model.dt, model.t_max)
        reference_steps = reference_step_count(model.dt, model.t_max)

        mode_results = {}
        for mode in modes:
            n_steps = faithful_steps if mode == "faithful" else reference_steps
            exact_phi = _exact_result_nv(model, n_steps)
            mode_results[mode] = {
                "n_steps": n_steps,
                "phi_norm": exact_phi["phi_norm"],
                "phi_trace": exact_phi["phi_trace"],
            }

        eigvals = np.linalg.eigvals(model.hamiltonian)
        faithful_exact = _exact_result_nv(model, faithful_steps)
        reference_exact = _exact_result_nv(model, reference_steps)
        isotopes[str(isotope)] = {
            "dimensions": {
                "electronic": int(model.initial_psi.shape[0]),
                "nuclear": int(model.initial_chi.shape[0]),
                "combined": int(phi0.shape[0]),
            },
            "hamiltonian_hermitian": bool(np.allclose(model.hamiltonian, model.hamiltonian.conj().T)),
            "max_imag_eigenvalue_part": float(np.max(np.abs(eigvals.imag))),
            "modes": mode_results,
            "faithful_vs_reference_exact_delta": float(np.linalg.norm(faithful_exact["phi"] - reference_exact["phi"])),
        }
    return {"deterministic": isotopes}


def _audit_simulation_normal_denominator(spec: ScenarioSpec) -> dict[str, float]:
    scenario = spec.resolve("faithful")
    rng = np.random.default_rng(0)
    psi = scenario.initial_psi.copy()
    chi = scenario.initial_chi.copy()
    from scipy.linalg import expm

    unitary_1 = expm(-1.0j / scenario.model.hbar * scenario.model.h1 * scenario.dt)
    unitary_2 = expm(-1.0j / scenario.model.hbar * scenario.model.h2 * scenario.dt)
    sigma_x = scenario.model.a
    max_abs_difference = 0.0
    max_abs_norm_difference = 0.0

    for _ in range(scenario.n_steps):
        a_psi = scenario.model.a @ psi
        b_chi = scenario.model.b @ chi
        gamma = (np.linalg.norm(a_psi) * np.linalg.norm(b_chi)) / (np.linalg.norm(psi) * np.linalg.norm(chi))
        if rng.random() < gamma * scenario.dt:
            psi = np.sqrt(1.0j) * (np.linalg.norm(psi) / np.linalg.norm(a_psi)) * a_psi
            chi = np.sqrt(1.0j) * (np.linalg.norm(chi) / np.linalg.norm(b_chi)) * b_chi
        else:
            psi = unitary_1 @ psi + 0.5 * gamma * psi * scenario.dt
            chi = unitary_2 @ chi + 0.5 * gamma * chi * scenario.dt

        wrong = (chi.conj().T @ sigma_x @ chi) / (np.linalg.norm(psi) ** 2)
        correct = (chi.conj().T @ sigma_x @ chi) / (np.linalg.norm(chi) ** 2)
        max_abs_difference = max(max_abs_difference, abs(complex(wrong - correct)))
        max_abs_norm_difference = max(max_abs_norm_difference, abs(np.linalg.norm(psi) - np.linalg.norm(chi)))

    return {
        "max_abs_difference": float(max_abs_difference),
        "max_abs_norm_difference": float(max_abs_norm_difference),
    }


def _exact_result_nv(model: Any, n_steps: int) -> Any:
    from scipy.linalg import expm

    phi = kron_state(model.initial_psi, model.initial_chi, order=PRODUCT_ORDER_PSI_CHI)
    unitary = expm(-1.0j / model.hbar * model.hamiltonian * model.dt)
    for _ in range(n_steps):
        phi = unitary @ phi
    return {
        "phi": phi,
        "phi_norm": float(np.linalg.norm(phi)),
        "phi_trace": trace_metric(phi),
    }


def run_selected_suites(suite_name: str, mode_name: str) -> dict[str, Any]:
    modes = ["faithful", "reference"] if mode_name == "both" else [mode_name]
    suites: dict[str, Any] = {}

    if suite_name in ("core", "all"):
        suites["core"] = _run_core_suite(modes)
    if suite_name in ("higher-spin", "all"):
        suites["higher-spin"] = _run_higher_spin_suite(modes)
    if suite_name in ("nv", "all"):
        suites["nv"] = _run_nv_suite(modes)

    return {
        "metadata": {
            "core_sample_sizes": CORE_SAMPLE_SIZES,
            "core_seeds": CORE_SEEDS,
            "higher_spin_sample_sizes": HIGHER_SPIN_SAMPLE_SIZES,
            "higher_spin_seeds": HIGHER_SPIN_SEEDS,
            "requested_suite": suite_name,
            "requested_mode": mode_name,
        },
        "suites": suites,
    }
