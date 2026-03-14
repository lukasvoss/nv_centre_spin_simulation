"""Cluster-product Breuer solvers for interacting NV bath models."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .bath_observables import qubit_coherence_element
from .interacting_bath_model import InteractingBathModel


@dataclass(frozen=True)
class ClusteredTrajectoryResult:
    states: tuple[np.ndarray, ...]
    factor_norms: np.ndarray
    jump_count: int
    sx_history: np.ndarray | None = None
    sy_history: np.ndarray | None = None
    sz_history: np.ndarray | None = None
    rho_0m1_history: np.ndarray | None = None


@dataclass(frozen=True)
class ClusteredEnsembleResult:
    n_samples: int
    mean_sx: np.ndarray
    mean_sy: np.ndarray
    mean_sz: np.ndarray
    mean_rho_0m1: np.ndarray
    mean_factor_norms: np.ndarray
    mean_jump_count: float
    exact_coherence: np.ndarray | None = None
    exact_mean_sz: np.ndarray | None = None


def _expectation(state: np.ndarray, operator: np.ndarray) -> complex:
    norm_sq = float(np.real(state.conj() @ state))
    if norm_sq < 1e-30:
        return 0.0 + 0.0j
    return complex((state.conj() @ operator @ state) / norm_sq)


def _record_system_histories(
    system_state: np.ndarray,
    model: InteractingBathModel,
    sx_history: np.ndarray,
    sy_history: np.ndarray,
    sz_history: np.ndarray,
    rho_history: np.ndarray,
    index: int,
) -> None:
    sx_history[index] = float(np.real(_expectation(system_state, model.system_ops[0])))
    sy_history[index] = float(np.real(_expectation(system_state, model.system_ops[1])))
    sz_history[index] = float(np.real(_expectation(system_state, model.system_ops[2])))
    rho_history[index] = qubit_coherence_element(system_state)


def _factor_unitaries(model: InteractingBathModel) -> list[np.ndarray]:
    return [
        expm(-1.0j / model.hbar * local_hamiltonian * model.dt)
        for local_hamiltonian in model.local_hamiltonians
    ]


def _copy_initial_states(
    model: InteractingBathModel,
    initial_states: tuple[np.ndarray, ...] | None,
) -> list[np.ndarray]:
    source = model.initial_states if initial_states is None else initial_states
    return [state.astype(np.complex128, copy=True) for state in source]


def _run_clustered_trajectory(
    model: InteractingBathModel,
    rng: np.random.Generator,
    *,
    solver: str,
    record_history: bool,
    initial_states: tuple[np.ndarray, ...] | None = None,
) -> ClusteredTrajectoryResult:
    if solver == "jump":
        return _run_clustered_jump_like_trajectory(
            model,
            rng,
            record_history=record_history,
            initial_states=initial_states,
        )
    if solver == "mean_field":
        return _run_clustered_mean_field_like_trajectory(
            model,
            rng,
            record_history=record_history,
            initial_states=initial_states,
        )
    raise ValueError(f"Unsupported clustered solver {solver!r}.")


def _run_clustered_jump_like_trajectory(
    model: InteractingBathModel,
    rng: np.random.Generator,
    *,
    record_history: bool = False,
    initial_states: tuple[np.ndarray, ...] | None = None,
) -> ClusteredTrajectoryResult:
    states = _copy_initial_states(model, initial_states)
    unitaries = _factor_unitaries(model)
    pulse_steps = set(model.pulse_sequence.pulse_steps)

    if record_history:
        sx_history = np.zeros(model.n_steps + 1)
        sy_history = np.zeros(model.n_steps + 1)
        sz_history = np.zeros(model.n_steps + 1)
        rho_history = np.zeros(model.n_steps + 1, dtype=np.complex128)
        _record_system_histories(states[0], model, sx_history, sy_history, sz_history, rho_history, 0)

    jump_count = 0
    for step in range(model.n_steps):
        norms = [float(np.linalg.norm(state)) for state in states]
        rates = np.zeros(len(model.channels), dtype=float)
        left_images: list[np.ndarray | None] = [None] * len(model.channels)
        right_images: list[np.ndarray | None] = [None] * len(model.channels)
        left_image_norms = np.zeros(len(model.channels), dtype=float)
        right_image_norms = np.zeros(len(model.channels), dtype=float)

        for channel_index, channel in enumerate(model.channels):
            left_norm = norms[channel.left_factor]
            right_norm = norms[channel.right_factor]
            if left_norm < 1e-30 or right_norm < 1e-30:
                continue
            left_image = channel.left_op @ states[channel.left_factor]
            right_image = channel.right_op @ states[channel.right_factor]
            left_image_norm = float(np.linalg.norm(left_image))
            right_image_norm = float(np.linalg.norm(right_image))
            left_images[channel_index] = left_image
            right_images[channel_index] = right_image
            left_image_norms[channel_index] = left_image_norm
            right_image_norms[channel_index] = right_image_norm
            rates[channel_index] = (left_image_norm * right_image_norm) / (left_norm * right_norm)

        gamma_total = float(np.sum(rates))
        probability = min(1.0, gamma_total * model.dt)
        if gamma_total > 1e-30 and rng.random() < probability:
            channel_index = int(rng.choice(len(model.channels), p=rates / gamma_total))
            channel = model.channels[channel_index]
            left_image = left_images[channel_index]
            right_image = right_images[channel_index]
            if left_image is None or right_image is None:
                raise RuntimeError("Selected a zero-rate channel.")
            states[channel.left_factor] = (
                np.sqrt(1.0j) * (norms[channel.left_factor] / left_image_norms[channel_index]) * left_image
            )
            states[channel.right_factor] = (
                np.sqrt(1.0j) * (norms[channel.right_factor] / right_image_norms[channel_index]) * right_image
            )
            jump_count += 1
        else:
            gamma_incident = np.zeros(len(states), dtype=float)
            for channel_index, channel in enumerate(model.channels):
                gamma_incident[channel.left_factor] += rates[channel_index]
                gamma_incident[channel.right_factor] += rates[channel_index]
            for factor_index, unitary in enumerate(unitaries):
                states[factor_index] = unitary @ states[factor_index] + 0.5 * gamma_incident[factor_index] * states[factor_index] * model.dt

        if (step + 1) in pulse_steps:
            states[0] = model.pulse_sequence.system_pulse @ states[0]

        if record_history:
            _record_system_histories(states[0], model, sx_history, sy_history, sz_history, rho_history, step + 1)

    factor_norms = np.array([float(np.linalg.norm(state)) for state in states], dtype=float)
    return ClusteredTrajectoryResult(
        states=tuple(states),
        factor_norms=factor_norms,
        jump_count=jump_count,
        sx_history=sx_history if record_history else None,
        sy_history=sy_history if record_history else None,
        sz_history=sz_history if record_history else None,
        rho_0m1_history=rho_history if record_history else None,
    )


def run_clustered_jump_trajectory(
    model: InteractingBathModel,
    rng: np.random.Generator,
    *,
    record_history: bool = False,
    initial_states: tuple[np.ndarray, ...] | None = None,
) -> ClusteredTrajectoryResult:
    return _run_clustered_jump_like_trajectory(
        model,
        rng,
        record_history=record_history,
        initial_states=initial_states,
    )


def _run_clustered_mean_field_like_trajectory(
    model: InteractingBathModel,
    rng: np.random.Generator,
    *,
    record_history: bool = False,
    initial_states: tuple[np.ndarray, ...] | None = None,
) -> ClusteredTrajectoryResult:
    states = _copy_initial_states(model, initial_states)
    unitaries = _factor_unitaries(model)
    pulse_steps = set(model.pulse_sequence.pulse_steps)
    identities = [np.eye(state.shape[0], dtype=np.complex128) for state in states]

    if record_history:
        sx_history = np.zeros(model.n_steps + 1)
        sy_history = np.zeros(model.n_steps + 1)
        sz_history = np.zeros(model.n_steps + 1)
        rho_history = np.zeros(model.n_steps + 1, dtype=np.complex128)
        _record_system_histories(states[0], model, sx_history, sy_history, sz_history, rho_history, 0)

    jump_count = 0
    for step in range(model.n_steps):
        norms = [float(np.linalg.norm(state)) for state in states]
        rates = np.zeros(len(model.channels), dtype=float)
        gamma_incident = np.zeros(len(states), dtype=float)
        drifts = [np.zeros_like(state) for state in states]
        delta_left_images: list[np.ndarray | None] = [None] * len(model.channels)
        delta_right_images: list[np.ndarray | None] = [None] * len(model.channels)
        delta_left_norms = np.zeros(len(model.channels), dtype=float)
        delta_right_norms = np.zeros(len(model.channels), dtype=float)

        for channel_index, channel in enumerate(model.channels):
            left_state = states[channel.left_factor]
            right_state = states[channel.right_factor]
            left_norm = norms[channel.left_factor]
            right_norm = norms[channel.right_factor]
            if left_norm < 1e-30 or right_norm < 1e-30:
                continue
            mean_left = _expectation(left_state, channel.left_op)
            mean_right = _expectation(right_state, channel.right_op)
            delta_left = channel.left_op - mean_left * identities[channel.left_factor]
            delta_right = channel.right_op - mean_right * identities[channel.right_factor]
            delta_left_image = delta_left @ left_state
            delta_right_image = delta_right @ right_state
            delta_left_norm = float(np.linalg.norm(delta_left_image))
            delta_right_norm = float(np.linalg.norm(delta_right_image))
            delta_left_images[channel_index] = delta_left_image
            delta_right_images[channel_index] = delta_right_image
            delta_left_norms[channel_index] = delta_left_norm
            delta_right_norms[channel_index] = delta_right_norm
            rates[channel_index] = (delta_left_norm * delta_right_norm) / (left_norm * right_norm)
            gamma_incident[channel.left_factor] += rates[channel_index]
            gamma_incident[channel.right_factor] += rates[channel_index]
            drifts[channel.left_factor] += 1.0j * mean_right * (channel.left_op @ left_state) * model.dt
            drifts[channel.right_factor] += 1.0j * mean_left * (channel.right_op @ right_state) * model.dt

        gamma_total = float(np.sum(rates))
        probability = min(1.0, gamma_total * model.dt)
        if gamma_total > 1e-30 and rng.random() < probability:
            channel_index = int(rng.choice(len(model.channels), p=rates / gamma_total))
            channel = model.channels[channel_index]
            delta_left_image = delta_left_images[channel_index]
            delta_right_image = delta_right_images[channel_index]
            if delta_left_image is None or delta_right_image is None:
                raise RuntimeError("Selected a zero-rate fluctuation channel.")
            states[channel.left_factor] = (
                np.sqrt(1.0j) * (norms[channel.left_factor] / delta_left_norms[channel_index]) * delta_left_image
            )
            states[channel.right_factor] = (
                np.sqrt(1.0j) * (norms[channel.right_factor] / delta_right_norms[channel_index]) * delta_right_image
            )
            jump_count += 1
        else:
            for factor_index, unitary in enumerate(unitaries):
                states[factor_index] = (
                    unitary @ states[factor_index]
                    + drifts[factor_index]
                    + 0.5 * gamma_incident[factor_index] * states[factor_index] * model.dt
                )

        if (step + 1) in pulse_steps:
            states[0] = model.pulse_sequence.system_pulse @ states[0]

        if record_history:
            _record_system_histories(states[0], model, sx_history, sy_history, sz_history, rho_history, step + 1)

    factor_norms = np.array([float(np.linalg.norm(state)) for state in states], dtype=float)
    return ClusteredTrajectoryResult(
        states=tuple(states),
        factor_norms=factor_norms,
        jump_count=jump_count,
        sx_history=sx_history if record_history else None,
        sy_history=sy_history if record_history else None,
        sz_history=sz_history if record_history else None,
        rho_0m1_history=rho_history if record_history else None,
    )


def run_clustered_mean_field_trajectory(
    model: InteractingBathModel,
    rng: np.random.Generator,
    *,
    record_history: bool = False,
    initial_states: tuple[np.ndarray, ...] | None = None,
) -> ClusteredTrajectoryResult:
    return _run_clustered_mean_field_like_trajectory(
        model,
        rng,
        record_history=record_history,
        initial_states=initial_states,
    )


def _trajectory_worker(model: InteractingBathModel, solver: str, seed: int) -> ClusteredTrajectoryResult:
    rng = np.random.default_rng(seed)
    return _run_clustered_trajectory(model, rng, solver=solver, record_history=True)


def run_clustered_breuer_ensemble(
    model: InteractingBathModel,
    *,
    n_samples: int,
    seed: int,
    solver: str = "jump",
    workers: int = 1,
    exact_anchor: bool = False,
) -> ClusteredEnsembleResult:
    """Run an ensemble of clustered Breuer trajectories."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    seed_sequence = np.random.SeedSequence(seed)
    sample_seeds = [
        int(child.generate_state(1, dtype=np.uint32)[0])
        for child in seed_sequence.spawn(n_samples)
    ]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            trajectories = list(executor.map(_trajectory_worker, [model] * n_samples, [solver] * n_samples, sample_seeds))
    else:
        trajectories = [_trajectory_worker(model, solver, sample_seed) for sample_seed in sample_seeds]

    all_sx = np.stack([trajectory.sx_history for trajectory in trajectories if trajectory.sx_history is not None], axis=0)
    all_sy = np.stack([trajectory.sy_history for trajectory in trajectories if trajectory.sy_history is not None], axis=0)
    all_sz = np.stack([trajectory.sz_history for trajectory in trajectories if trajectory.sz_history is not None], axis=0)
    all_rho = np.stack([trajectory.rho_0m1_history for trajectory in trajectories if trajectory.rho_0m1_history is not None], axis=0)
    all_norms = np.stack([trajectory.factor_norms for trajectory in trajectories], axis=0)
    all_jumps = np.array([trajectory.jump_count for trajectory in trajectories], dtype=float)

    exact_coherence = None
    exact_mean_sz = None
    if exact_anchor:
        from .interacting_exact import propagate_exact_interacting_observables

        exact = propagate_exact_interacting_observables(model)
        exact_coherence = exact.coherence_0m1
        exact_mean_sz = exact.mean_sz

    return ClusteredEnsembleResult(
        n_samples=n_samples,
        mean_sx=np.mean(all_sx, axis=0),
        mean_sy=np.mean(all_sy, axis=0),
        mean_sz=np.mean(all_sz, axis=0),
        mean_rho_0m1=np.mean(all_rho, axis=0),
        mean_factor_norms=np.mean(all_norms, axis=0),
        mean_jump_count=float(np.mean(all_jumps)),
        exact_coherence=exact_coherence,
        exact_mean_sz=exact_mean_sz,
    )
