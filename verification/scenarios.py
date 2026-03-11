from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .models import (
    PRODUCT_ORDER_CHI_PSI,
    PRODUCT_ORDER_PSI_CHI,
    LocalModel,
    build_higher_spin_model,
    build_two_spin_model,
    matlab_step_count,
    reference_step_count,
)


def _as_complex(array: np.ndarray) -> np.ndarray:
    return np.array(array, dtype=np.complex128)


@dataclass(frozen=True)
class ResolvedScenario:
    name: str
    suite: str
    source_script: str
    algorithm: str
    model: LocalModel
    initial_psi: np.ndarray
    initial_chi: np.ndarray
    dt: float
    t_max: float
    n_steps: int
    product_order: str
    mode: str
    notes: str = ""

    def with_changes(
        self,
        *,
        product_order: str | None = None,
        n_steps: int | None = None,
    ) -> "ResolvedScenario":
        return replace(
            self,
            product_order=product_order or self.product_order,
            n_steps=n_steps if n_steps is not None else self.n_steps,
        )


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    suite: str
    source_script: str
    algorithm: str
    model: LocalModel
    initial_psi: np.ndarray
    initial_chi: np.ndarray
    dt: float
    t_max: float
    faithful_order: str = PRODUCT_ORDER_PSI_CHI
    corrected_order: str = PRODUCT_ORDER_PSI_CHI
    normalized_initial_psi: np.ndarray | None = None
    normalized_initial_chi: np.ndarray | None = None
    normalized_dt: float | None = None
    normalized_t_max: float | None = None
    normalized_order: str | None = None
    notes: str = ""

    def resolve(self, mode: str) -> ResolvedScenario:
        if mode == "faithful":
            dt = self.dt
            t_max = self.t_max
            initial_psi = _as_complex(self.initial_psi)
            initial_chi = _as_complex(self.initial_chi)
            order = self.faithful_order
            n_steps = matlab_step_count(dt, t_max)
        elif mode == "reference":
            dt = self.normalized_dt if self.normalized_dt is not None else self.dt
            t_max = self.normalized_t_max if self.normalized_t_max is not None else self.t_max
            initial_psi = _as_complex(self.normalized_initial_psi if self.normalized_initial_psi is not None else self.initial_psi)
            initial_chi = _as_complex(self.normalized_initial_chi if self.normalized_initial_chi is not None else self.initial_chi)
            order = self.normalized_order or self.corrected_order
            n_steps = reference_step_count(dt, t_max)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        return ResolvedScenario(
            name=self.name,
            suite=self.suite,
            source_script=self.source_script,
            algorithm=self.algorithm,
            model=self.model,
            initial_psi=initial_psi,
            initial_chi=initial_chi,
            dt=dt,
            t_max=t_max,
            n_steps=n_steps,
            product_order=order,
            mode=mode,
            notes=self.notes,
        )

    def corrected_script_variant(self) -> ResolvedScenario:
        return ResolvedScenario(
            name=self.name,
            suite=self.suite,
            source_script=self.source_script,
            algorithm=self.algorithm,
            model=self.model,
            initial_psi=_as_complex(self.initial_psi),
            initial_chi=_as_complex(self.initial_chi),
            dt=self.dt,
            t_max=self.t_max,
            n_steps=reference_step_count(self.dt, self.t_max),
            product_order=self.corrected_order,
            mode="script-corrected",
            notes=self.notes,
        )

    def order_corrected_variant(self) -> ResolvedScenario:
        faithful = self.resolve("faithful")
        return faithful.with_changes(product_order=self.corrected_order)

    def step_corrected_variant(self) -> ResolvedScenario:
        faithful = self.resolve("faithful")
        return faithful.with_changes(n_steps=reference_step_count(self.dt, self.t_max))


def _phase_superposition(entries: list[complex]) -> np.ndarray:
    vector = np.array(entries, dtype=np.complex128)
    return vector / np.linalg.norm(vector)


def core_scenarios() -> list[ScenarioSpec]:
    model = build_two_spin_model()
    psi = _phase_superposition([1.0, 1.0j])
    chi_plus = _phase_superposition([1.0j, 1.0])
    chi_minus = _phase_superposition([1.0j, -1.0j])

    return [
        ScenarioSpec(
            name="test_unitary",
            suite="core",
            source_script="matlab_code/good_versions/Test_UnitaryProp_H_I.m",
            algorithm="exact_unitary",
            model=model,
            initial_psi=psi,
            initial_chi=chi_plus,
            dt=1e-2,
            t_max=1.0,
            notes="Exact four-dimensional benchmark.",
        ),
        ScenarioSpec(
            name="test_jumps",
            suite="core",
            source_script="matlab_code/good_versions/Test_Jumps_H_I.m",
            algorithm="normal_jump",
            model=model,
            initial_psi=psi,
            initial_chi=chi_plus,
            dt=1e-2,
            t_max=1.0,
            notes="Minimal stochastic benchmark used as the cleanest jump reference.",
        ),
        ScenarioSpec(
            name="simulation_normal",
            suite="core",
            source_script="matlab_code/good_versions/Simulation_normal.m",
            algorithm="normal_jump",
            model=model,
            initial_psi=psi,
            initial_chi=chi_minus,
            dt=1e-2,
            t_max=4.0,
            normalized_initial_psi=psi,
            normalized_initial_chi=chi_plus,
            normalized_dt=1e-2,
            normalized_t_max=1.0,
            normalized_order=PRODUCT_ORDER_PSI_CHI,
            notes="Extended normal-jump script with different initial chi and longer time horizon.",
        ),
        ScenarioSpec(
            name="simulation_meanfield",
            suite="core",
            source_script="matlab_code/good_versions/Simulation_Meanfield.m",
            algorithm="mean_field_jump",
            model=model,
            initial_psi=psi,
            initial_chi=chi_plus,
            dt=1e-2,
            t_max=1.0,
            faithful_order=PRODUCT_ORDER_CHI_PSI,
            corrected_order=PRODUCT_ORDER_PSI_CHI,
            normalized_initial_psi=psi,
            normalized_initial_chi=chi_plus,
            normalized_dt=1e-2,
            normalized_t_max=1.0,
            normalized_order=PRODUCT_ORDER_PSI_CHI,
            notes="Mean-field script storing Phi as kron(chi, psi) in the archived MATLAB.",
        ),
    ]


def higher_spin_scenarios(spin: float = 2.5) -> list[ScenarioSpec]:
    model = build_higher_spin_model(spin)
    dim = model.system_dim
    psi = np.zeros(dim, dtype=np.complex128)
    chi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0
    chi[-1] = 1.0

    return [
        ScenarioSpec(
            name="variable_dimensions_unitary",
            suite="higher-spin",
            source_script="matlab_code/experimental_versions/VariableDimensions_UnitaryProp.m",
            algorithm="exact_unitary",
            model=model,
            initial_psi=psi,
            initial_chi=chi,
            dt=1e-2,
            t_max=1.0,
            notes="Exact higher-spin benchmark for s=5/2.",
        ),
        ScenarioSpec(
            name="variable_dimensions_jumps",
            suite="higher-spin",
            source_script="matlab_code/experimental_versions/VariableDimensions_Jumps.m",
            algorithm="normal_jump",
            model=model,
            initial_psi=psi,
            initial_chi=chi,
            dt=1e-2,
            t_max=1.0,
            notes="Higher-spin normal-jump benchmark for s=5/2.",
        ),
        ScenarioSpec(
            name="variable_dimensions_meanfield",
            suite="higher-spin",
            source_script="matlab_code/experimental_versions/VariableDimensions_Meanfield.m",
            algorithm="mean_field_jump",
            model=model,
            initial_psi=psi,
            initial_chi=chi,
            dt=1e-2,
            t_max=1.0,
            notes="Higher-spin mean-field benchmark for s=5/2.",
        ),
    ]
