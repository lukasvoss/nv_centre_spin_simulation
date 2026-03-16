"""Nonequilibrium NV + 13C bath model built on the interacting-bath layer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interacting_bath_model import InteractingBathModel, build_interacting_bath_model
from .nv_bath_model import build_nv_initial_state


@dataclass(frozen=True)
class ResetProtocol:
    target_state_label: str = "ms0"
    reset_probability: float = 1.0
    dephasing_probability: float = 0.0
    imperfect_reset_probability: float = 0.0


@dataclass(frozen=True)
class MeasurementProtocol:
    mode: str = "conditioned_projective"
    kept_outcome_label: str = "ms0"
    dephasing_probability: float = 0.0


@dataclass(frozen=True)
class CycleProtocol:
    prepare_state_label: str = "ramsey-0-1"


@dataclass(frozen=True)
class NonequilibriumBathModel:
    interacting_model: InteractingBathModel
    reset_protocol: ResetProtocol
    measurement_protocol: MeasurementProtocol
    cycle_protocol: CycleProtocol
    prepare_state: np.ndarray
    reset_target_state: np.ndarray
    initial_factor_states: tuple[np.ndarray, ...]
    initial_bath_state: np.ndarray
    measurement_projector: np.ndarray | None
    phase_flip_operator: np.ndarray

    @property
    def n_bath(self) -> int:
        return self.interacting_model.n_bath

    @property
    def hbar(self) -> float:
        return self.interacting_model.hbar

    @property
    def cluster_max_size(self) -> int:
        return self.interacting_model.cluster_max_size

    @property
    def sequence_name(self) -> str:
        return self.interacting_model.sequence_name


def _build_measurement_projector(label: str) -> np.ndarray:
    if label == "ms+1":
        return np.diag([1.0, 0.0, 0.0]).astype(np.complex128)
    if label == "ms0":
        return np.diag([0.0, 1.0, 0.0]).astype(np.complex128)
    if label == "ms-1":
        return np.diag([0.0, 0.0, 1.0]).astype(np.complex128)
    raise ValueError(f"Unsupported projective measurement label {label!r}.")


def build_nonequilibrium_bath_model(
    n_bath: int,
    r_min: float,
    r_max: float,
    *,
    B_z: float = 0.0,
    seed: int = 42,
    hbar: float = 1.0,
    dt: float = 1e-2,
    t_max: float = 1.0,
    freq_unit_hz: float = 1e9,
    sequence: str = "ramsey",
    lambda_bb: float = 1.0,
    cluster_max_size: int = 2,
    reset_protocol: ResetProtocol | None = None,
    measurement_protocol: MeasurementProtocol | None = None,
    prepare_state_label: str = "ramsey-0-1",
    bath_initial_state_mode: str = "random-z-product",
    nv_bath_coupling_scale: float = 1.0,
    bath_config: "BathConfiguration | None" = None,
) -> NonequilibriumBathModel:
    reset_protocol = reset_protocol or ResetProtocol()
    measurement_protocol = measurement_protocol or MeasurementProtocol()
    interacting_model = build_interacting_bath_model(
        n_bath,
        r_min,
        r_max,
        B_z=B_z,
        seed=seed,
        hbar=hbar,
        dt=dt,
        t_max=t_max,
        freq_unit_hz=freq_unit_hz,
        nv_state=prepare_state_label,
        lambda_bb=lambda_bb,
        cluster_max_size=cluster_max_size,
        sequence=sequence,
        nv_bath_coupling_scale=nv_bath_coupling_scale,
        bath_config=bath_config,
    )
    projector = None
    if measurement_protocol.mode == "conditioned_projective":
        projector = _build_measurement_projector(measurement_protocol.kept_outcome_label)
    elif measurement_protocol.mode not in {"none", "dephase"}:
        raise ValueError(f"Unsupported measurement mode {measurement_protocol.mode!r}.")
    initial_factor_states, initial_bath_state = _build_bath_initial_states(
        interacting_model,
        seed=seed,
        mode=bath_initial_state_mode,
    )
    return NonequilibriumBathModel(
        interacting_model=interacting_model,
        reset_protocol=reset_protocol,
        measurement_protocol=measurement_protocol,
        cycle_protocol=CycleProtocol(prepare_state_label=prepare_state_label),
        prepare_state=build_nv_initial_state(prepare_state_label),
        reset_target_state=build_nv_initial_state(reset_protocol.target_state_label),
        initial_factor_states=initial_factor_states,
        initial_bath_state=initial_bath_state,
        measurement_projector=projector,
        phase_flip_operator=np.diag([1.0, 1.0, -1.0]).astype(np.complex128),
    )


def _build_single_spin_bath_state(mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "up":
        return np.array([1.0, 0.0], dtype=np.complex128)
    if mode == "x-product":
        return np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    if mode == "random-z-product":
        return np.array([1.0, 0.0], dtype=np.complex128) if rng.random() < 0.5 else np.array([0.0, 1.0], dtype=np.complex128)
    if mode == "thermal":
        # Random pure state from infinite-temperature ensemble (Haar-random on Bloch sphere)
        theta = np.arccos(1.0 - 2.0 * rng.random())
        phi = 2.0 * np.pi * rng.random()
        return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)], dtype=np.complex128)
    raise ValueError(f"Unsupported bath initial state mode {mode!r}.")


def _build_bath_initial_states(
    interacting_model: InteractingBathModel,
    *,
    seed: int,
    mode: str,
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    rng = np.random.default_rng(seed + 17)
    single_spin_states = [
        _build_single_spin_bath_state(mode, rng)
        for _ in range(interacting_model.n_bath)
    ]
    factor_states = [interacting_model.base_model.psi0.copy()]
    for cluster in interacting_model.clusters:
        cluster_state = np.array([1.0 + 0.0j], dtype=np.complex128)
        for spin_index in cluster.spin_indices:
            cluster_state = np.kron(cluster_state, single_spin_states[spin_index])
        factor_states.append(cluster_state)
    bath_state = np.array([1.0 + 0.0j], dtype=np.complex128)
    for spin_state in single_spin_states:
        bath_state = np.kron(bath_state, spin_state)
    return tuple(factor_states), bath_state
