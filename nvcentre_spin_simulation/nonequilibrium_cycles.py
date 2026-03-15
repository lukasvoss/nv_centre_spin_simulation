"""Repeated-cycle nonequilibrium propagation for NV + 13C bath models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bath_observables import coherence_amplitude_from_density_element, qubit_coherence_element
from .clustered_breuer import run_clustered_jump_trajectory, run_clustered_mean_field_trajectory
from .interacting_bath_model import InteractingBathModel
from .interacting_exact import build_full_interacting_hamiltonian, _full_system_pulse, exact_system_observables, propagate_exact_interacting_observables
from .nonequilibrium_bath_model import NonequilibriumBathModel


@dataclass(frozen=True)
class BathStateDescriptor:
    total_polarization_z: float
    cluster_polarizations_z: np.ndarray
    mean_linear_entropy_proxy: float
    correlation_weight_proxy: float
    bath_entanglement_negativity: float = 0.0
    three_tangle: float | None = None
    min_bipartite_negativity: float = 0.0


@dataclass(frozen=True)
class NonequilibriumTrajectoryResult:
    states: tuple[np.ndarray, ...]
    log_weight: float
    keep_probability_history: np.ndarray
    pre_measurement_mean_sx: np.ndarray
    pre_measurement_mean_sy: np.ndarray
    pre_measurement_mean_sz: np.ndarray
    pre_measurement_rho_0m1: np.ndarray
    bath_polarization_z: np.ndarray
    bath_entropy_proxy: np.ndarray
    bath_correlation_proxy: np.ndarray
    cluster_polarization_z: np.ndarray
    jump_count_history: np.ndarray
    bath_entanglement_negativity: np.ndarray


@dataclass(frozen=True)
class NonequilibriumCycleEnsembleResult:
    n_samples: int
    cycle_indices: np.ndarray
    pre_measurement_mean_sx: np.ndarray
    pre_measurement_mean_sy: np.ndarray
    pre_measurement_mean_sz: np.ndarray
    pre_measurement_rho_0m1: np.ndarray
    pre_measurement_coherence: np.ndarray
    post_cycle_bath_polarization_z: np.ndarray
    post_cycle_bath_entropy_proxy: np.ndarray
    post_cycle_bath_correlation_proxy: np.ndarray
    post_cycle_cluster_polarizations_z: np.ndarray
    mean_keep_probability: np.ndarray
    effective_sample_size: np.ndarray
    mean_jump_count: np.ndarray
    post_cycle_bath_entanglement_negativity: np.ndarray
    exact_pre_measurement_coherence: np.ndarray | None = None
    exact_post_cycle_bath_polarization_z: np.ndarray | None = None
    exact_keep_probability: np.ndarray | None = None


@dataclass(frozen=True)
class ExactNonequilibriumCycleResult:
    cycle_indices: np.ndarray
    pre_measurement_mean_sx: np.ndarray
    pre_measurement_mean_sy: np.ndarray
    pre_measurement_mean_sz: np.ndarray
    pre_measurement_rho_0m1: np.ndarray
    pre_measurement_coherence: np.ndarray
    post_cycle_bath_polarization_z: np.ndarray
    post_cycle_bath_entropy_proxy: np.ndarray
    post_cycle_bath_correlation_proxy: np.ndarray
    post_cycle_cluster_polarizations_z: np.ndarray
    post_cycle_bath_entanglement_negativity: np.ndarray
    keep_probability: np.ndarray
    cumulative_log_success_probability: float
    final_bath_state: np.ndarray
    nv_bath_linear_entropy: np.ndarray | None = None
    post_cycle_three_tangle: np.ndarray | None = None
    post_cycle_min_bipartite_negativity: np.ndarray | None = None


def _expectation(state: np.ndarray, operator: np.ndarray) -> complex:
    norm_sq = float(np.real(state.conj() @ state))
    if norm_sq < 1e-30:
        return 0.0 + 0.0j
    return complex((state.conj() @ operator @ state) / norm_sq)


def _two_spin_reduced_density(state: np.ndarray, i: int, j: int, n_sites: int) -> np.ndarray:
    """Partial trace to 4x4 density matrix for spins i and j from an n_sites-qubit state."""
    tensor = state.reshape((2,) * n_sites)
    norm_sq = float(np.real(state.conj() @ state))
    if norm_sq < 1e-30:
        return np.eye(4, dtype=np.complex128) / 4.0
    # Move spins i, j to the first two axes
    axes_order = [i, j] + [k for k in range(n_sites) if k != i and k != j]
    tensor = np.transpose(tensor, axes_order)
    reshaped = tensor.reshape(4, -1)
    rho = (reshaped @ reshaped.conj().T) / norm_sq
    return rho


def _partial_transpose_negativity(rho_4x4: np.ndarray) -> float:
    """Compute the negativity of a 4x4 two-qubit density matrix via partial transpose."""
    # Reshape to (2,2,2,2), partial transpose on subsystem B (indices 1,3)
    rho_t = rho_4x4.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    eigenvalues = np.linalg.eigvalsh(rho_t)
    return float(np.sum(np.abs(eigenvalues[eigenvalues < -1e-15])))


def _concurrence_2qubit(rho_4x4: np.ndarray) -> float:
    """Compute the concurrence of a 4x4 two-qubit density matrix via the Wootters formula."""
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    yy = np.kron(sigma_y, sigma_y)
    rho_tilde = yy @ rho_4x4.conj() @ yy
    product = rho_4x4 @ rho_tilde
    eigenvalues = np.sort(np.real(np.linalg.eigvals(product)))[::-1]
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    sqrt_eigenvalues = np.sqrt(eigenvalues)
    concurrence = max(0.0, sqrt_eigenvalues[0] - sqrt_eigenvalues[1] - sqrt_eigenvalues[2] - sqrt_eigenvalues[3])
    return float(concurrence)


def _concurrence_bipartite(state: np.ndarray, n_sites: int, i: int, j: int) -> float:
    """Concurrence of the reduced density matrix for spins i and j."""
    rho_ij = _two_spin_reduced_density(state, i, j, n_sites)
    return _concurrence_2qubit(rho_ij)


def _concurrence_1_vs_rest(state: np.ndarray, qubit_index: int, n_sites: int) -> float:
    """Concurrence of qubit_index vs all other qubits (bipartition into 1 vs n-1).

    For a pure state |psi>, C_A(BC) = 2*sqrt(det(rho_A)).
    """
    rho_a = _single_spin_density_from_bath_state(state, qubit_index, n_sites)
    det_val = float(np.real(np.linalg.det(rho_a)))
    det_val = max(0.0, det_val)
    return 2.0 * np.sqrt(det_val)


def _three_tangle(state_3qubit: np.ndarray) -> float:
    """Three-tangle (residual entanglement) for a pure 3-qubit state.

    tau = C_A(BC)^2 - C_AB^2 - C_AC^2  (Coffman-Kundu-Wootters 2000).
    """
    if state_3qubit.size != 8:
        return 0.0
    norm_sq = float(np.real(state_3qubit.conj() @ state_3qubit))
    if norm_sq < 1e-30:
        return 0.0
    state = state_3qubit / np.sqrt(norm_sq)
    c_a_bc = _concurrence_1_vs_rest(state, 0, 3)
    c_ab = _concurrence_bipartite(state, 3, 0, 1)
    c_ac = _concurrence_bipartite(state, 3, 0, 2)
    tau = c_a_bc ** 2 - c_ab ** 2 - c_ac ** 2
    return max(0.0, float(tau))


def _bipartite_negativity(state: np.ndarray, n_sites: int, partition_a: tuple[int, ...]) -> float:
    """Negativity for a bipartition of a pure state into partition_a vs complement."""
    dim_a = 2 ** len(partition_a)
    dim_b = 2 ** (n_sites - len(partition_a))
    # Reorder axes so partition_a indices come first
    complement = tuple(i for i in range(n_sites) if i not in partition_a)
    axes_order = list(partition_a) + list(complement)
    tensor = state.reshape((2,) * n_sites)
    tensor = np.transpose(tensor, axes_order)
    mat = tensor.reshape(dim_a, dim_b)
    norm_sq = float(np.real(state.conj() @ state))
    if norm_sq < 1e-30:
        return 0.0
    rho_ab = np.outer(state, state.conj()) / norm_sq
    # For a pure state, negativity from the bipartition = (sum of singular values - 1) / 2
    singular_values = np.linalg.svd(mat / np.sqrt(norm_sq), compute_uv=False)
    # Negativity = (trace_norm(rho^PT) - 1) / 2
    # For a pure state, trace_norm(rho^PT) = (sum_i s_i)^2 where s_i are singular values
    # Actually, use: negativity = sum_i (s_i^2 - 1 indicator) ... no, compute directly.
    # Direct: form the reduced density matrix and compute its negativity via partial transpose.
    rho_bipartite = (mat @ mat.conj().T) / norm_sq  # rho_A
    # For pure state, negativity of bipartition = sum of (|lambda| for negative lambda of rho^PT)
    # But rho^PT for the full pure state is more complex. Use the tensor product structure.
    # Simpler: build the 2^n x 2^n rho matrix and partial transpose over the A partition.
    full_tensor = np.outer(state, state.conj()) / norm_sq
    # Reshape as (dim_a, dim_b, dim_a, dim_b) after reordering
    reordered = state.reshape((2,) * n_sites)
    reordered = np.transpose(reordered, axes_order).reshape(-1)
    rho_full = np.outer(reordered, reordered.conj()) / norm_sq
    rho_reshaped = rho_full.reshape(dim_a, dim_b, dim_a, dim_b)
    rho_pt = rho_reshaped.transpose(2, 1, 0, 3).reshape(dim_a * dim_b, dim_a * dim_b)
    eigenvalues = np.linalg.eigvalsh(rho_pt)
    return float(np.sum(np.abs(eigenvalues[eigenvalues < -1e-15])))


def _min_bipartite_negativity(state: np.ndarray, n_sites: int) -> float:
    """Minimum bipartite negativity across all single-spin-vs-rest bipartitions."""
    if n_sites < 2:
        return 0.0
    negativities = []
    for i in range(n_sites):
        neg = _bipartite_negativity(state, n_sites, (i,))
        negativities.append(neg)
    return float(min(negativities))


def _compute_mean_entanglement_negativity_from_cluster_state(
    cluster_state: np.ndarray, n_sites: int
) -> float:
    """Mean pairwise entanglement negativity for all spin pairs in a cluster."""
    if n_sites < 2:
        return 0.0
    negativities = []
    for i in range(n_sites):
        for j in range(i + 1, n_sites):
            rho_ij = _two_spin_reduced_density(cluster_state, i, j, n_sites)
            negativities.append(_partial_transpose_negativity(rho_ij))
    return float(np.mean(negativities))


def _compute_mean_entanglement_negativity_from_bath_state(
    bath_state: np.ndarray, n_bath: int
) -> float:
    """Mean pairwise entanglement negativity for all bath spin pairs."""
    if n_bath < 2:
        return 0.0
    negativities = []
    for i in range(n_bath):
        for j in range(i + 1, n_bath):
            rho_ij = _two_spin_reduced_density(bath_state, i, j, n_bath)
            negativities.append(_partial_transpose_negativity(rho_ij))
    return float(np.mean(negativities))


def _single_spin_density_from_cluster_state(cluster_state: np.ndarray, local_index: int, n_sites: int) -> np.ndarray:
    tensor = cluster_state.reshape((2,) * n_sites)
    moved = np.moveaxis(tensor, local_index, 0).reshape(2, -1)
    norm_sq = float(np.real(cluster_state.conj() @ cluster_state))
    if norm_sq < 1e-30:
        return np.eye(2, dtype=np.complex128) / 2.0
    return (moved @ moved.conj().T) / norm_sq


def _single_spin_density_from_bath_state(bath_state: np.ndarray, spin_index: int, n_bath: int) -> np.ndarray:
    tensor = bath_state.reshape((2,) * n_bath)
    moved = np.moveaxis(tensor, spin_index, 0).reshape(2, -1)
    norm_sq = float(np.real(bath_state.conj() @ bath_state))
    if norm_sq < 1e-30:
        return np.eye(2, dtype=np.complex128) / 2.0
    return (moved @ moved.conj().T) / norm_sq


def compute_bath_state_descriptor_from_factor_states(
    states: tuple[np.ndarray, ...] | list[np.ndarray],
    model: InteractingBathModel,
) -> BathStateDescriptor:
    spin_polarizations = []
    spin_entropies = []
    cluster_polarizations = []
    cluster_negativities = []
    for cluster in model.clusters:
        cluster_state = states[1 + cluster.cluster_id]
        cluster_spin_polarizations = []
        n_sites = len(cluster.spin_indices)
        for local_index, spin_index in enumerate(cluster.spin_indices):
            rho_spin = _single_spin_density_from_cluster_state(cluster_state, local_index, n_sites)
            sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
            polarization = float(np.real(np.trace(rho_spin @ sigma_z)))
            cluster_spin_polarizations.append(polarization)
            spin_polarizations.append(polarization)
            purity = float(np.real(np.trace(rho_spin @ rho_spin)))
            spin_entropies.append(max(0.0, 1.0 - purity))
        cluster_polarizations.append(float(np.mean(cluster_spin_polarizations)))
        cluster_negativities.append(
            _compute_mean_entanglement_negativity_from_cluster_state(cluster_state, n_sites)
        )
    mean_entropy = float(np.mean(spin_entropies)) if spin_entropies else 0.0
    mean_negativity = float(np.mean(cluster_negativities)) if cluster_negativities else 0.0
    return BathStateDescriptor(
        total_polarization_z=float(np.mean(spin_polarizations)) if spin_polarizations else 0.0,
        cluster_polarizations_z=np.array(cluster_polarizations, dtype=float),
        mean_linear_entropy_proxy=mean_entropy,
        correlation_weight_proxy=mean_entropy,
        bath_entanglement_negativity=mean_negativity,
    )


def compute_bath_state_descriptor_from_bath_state(
    bath_state: np.ndarray,
    model: InteractingBathModel,
) -> BathStateDescriptor:
    spin_polarizations = []
    spin_entropies = []
    cluster_polarizations = []
    for cluster in model.clusters:
        cluster_spin_polarizations = []
        for spin_index in cluster.spin_indices:
            rho_spin = _single_spin_density_from_bath_state(bath_state, spin_index, model.n_bath)
            sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
            polarization = float(np.real(np.trace(rho_spin @ sigma_z)))
            cluster_spin_polarizations.append(polarization)
            spin_polarizations.append(polarization)
            purity = float(np.real(np.trace(rho_spin @ rho_spin)))
            spin_entropies.append(max(0.0, 1.0 - purity))
        cluster_polarizations.append(float(np.mean(cluster_spin_polarizations)))
    mean_entropy = float(np.mean(spin_entropies)) if spin_entropies else 0.0
    mean_negativity = _compute_mean_entanglement_negativity_from_bath_state(bath_state, model.n_bath)
    three_tangle_val = None
    min_bip_neg = 0.0
    if model.n_bath >= 3:
        min_bip_neg = _min_bipartite_negativity(bath_state, model.n_bath)
        if model.n_bath == 3:
            three_tangle_val = _three_tangle(bath_state)
    return BathStateDescriptor(
        total_polarization_z=float(np.mean(spin_polarizations)) if spin_polarizations else 0.0,
        cluster_polarizations_z=np.array(cluster_polarizations, dtype=float),
        mean_linear_entropy_proxy=mean_entropy,
        correlation_weight_proxy=mean_entropy,
        bath_entanglement_negativity=mean_negativity,
        three_tangle=three_tangle_val,
        min_bipartite_negativity=min_bip_neg,
    )


def _prepare_factor_states(states: tuple[np.ndarray, ...] | list[np.ndarray], model: NonequilibriumBathModel) -> tuple[np.ndarray, ...]:
    prepared = [state.astype(np.complex128, copy=True) for state in states]
    prepared[0] = model.prepare_state.copy()
    return tuple(prepared)


def _apply_conditioned_measurement_to_system_state(
    system_state: np.ndarray,
    model: NonequilibriumBathModel,
) -> tuple[np.ndarray, float]:
    protocol = model.measurement_protocol
    if protocol.mode == "none":
        return system_state.copy(), 1.0
    if protocol.mode == "dephase":
        return system_state.copy(), 1.0
    if model.measurement_projector is None:
        raise ValueError("Conditioned measurement requires a measurement projector.")
    projected = model.measurement_projector @ system_state
    norm_sq = float(np.real(system_state.conj() @ system_state))
    probability = 0.0 if norm_sq < 1e-30 else float(np.real(projected.conj() @ projected) / norm_sq)
    if probability < 1e-30:
        return system_state.copy(), 1e-30
    return projected / np.linalg.norm(projected), probability


def _apply_reset_to_system_state(system_state: np.ndarray, model: NonequilibriumBathModel, rng: np.random.Generator) -> np.ndarray:
    protocol = model.reset_protocol
    state = system_state.astype(np.complex128, copy=True)
    effective_reset_probability = protocol.reset_probability * max(0.0, 1.0 - protocol.imperfect_reset_probability)
    if rng.random() < effective_reset_probability:
        state = model.reset_target_state.copy()
    if protocol.dephasing_probability > 0.0 and rng.random() < protocol.dephasing_probability:
        state = model.phase_flip_operator @ state
    return state


def _weighted_statistics(values: np.ndarray, log_weights: np.ndarray) -> np.ndarray:
    finite = np.isfinite(log_weights)
    if not np.any(finite):
        return np.zeros(values.shape[1:], dtype=values.dtype)
    shifted = log_weights[finite] - np.max(log_weights[finite])
    weights = np.exp(shifted)
    weights = weights / np.sum(weights)
    return np.tensordot(weights, values[finite], axes=(0, 0))


def _effective_sample_size(log_weights: np.ndarray) -> float:
    finite = np.isfinite(log_weights)
    if not np.any(finite):
        return 0.0
    shifted = log_weights[finite] - np.max(log_weights[finite])
    weights = np.exp(shifted)
    if float(np.sum(weights)) < 1e-30:
        return 0.0
    weights = weights / np.sum(weights)
    return float(1.0 / np.sum(weights**2))


def run_nonequilibrium_trajectory(
    model: NonequilibriumBathModel,
    rng: np.random.Generator,
    *,
    n_cycles: int,
    solver: str,
    initial_states: tuple[np.ndarray, ...] | None = None,
) -> NonequilibriumTrajectoryResult:
    interacting_model = model.interacting_model
    states = tuple(model.initial_factor_states if initial_states is None else initial_states)
    keep_probability_history = np.zeros(n_cycles)
    pre_mean_sx = np.zeros(n_cycles)
    pre_mean_sy = np.zeros(n_cycles)
    pre_mean_sz = np.zeros(n_cycles)
    pre_rho = np.zeros(n_cycles, dtype=np.complex128)
    bath_polarization = np.zeros(n_cycles)
    bath_entropy = np.zeros(n_cycles)
    bath_correlation = np.zeros(n_cycles)
    bath_entanglement = np.zeros(n_cycles)
    cluster_polarizations = np.zeros((n_cycles, len(interacting_model.clusters)))
    jump_count_history = np.zeros(n_cycles)
    log_weight = 0.0

    for cycle_index in range(n_cycles):
        prepared_states = _prepare_factor_states(states, model)
        if solver == "jump":
            trajectory = run_clustered_jump_trajectory(
                interacting_model,
                rng,
                record_history=False,
                initial_states=prepared_states,
            )
        elif solver == "mean_field":
            trajectory = run_clustered_mean_field_trajectory(
                interacting_model,
                rng,
                record_history=False,
                initial_states=prepared_states,
            )
        else:
            raise ValueError(f"Unsupported nonequilibrium solver {solver!r}.")

        states = tuple(state.copy() for state in trajectory.states)
        pre_mean_sx[cycle_index] = float(np.real(_expectation(states[0], interacting_model.system_ops[0])))
        pre_mean_sy[cycle_index] = float(np.real(_expectation(states[0], interacting_model.system_ops[1])))
        pre_mean_sz[cycle_index] = float(np.real(_expectation(states[0], interacting_model.system_ops[2])))
        pre_rho[cycle_index] = qubit_coherence_element(states[0])
        descriptor = compute_bath_state_descriptor_from_factor_states(states, interacting_model)
        bath_polarization[cycle_index] = descriptor.total_polarization_z
        bath_entropy[cycle_index] = descriptor.mean_linear_entropy_proxy
        bath_correlation[cycle_index] = descriptor.correlation_weight_proxy
        bath_entanglement[cycle_index] = descriptor.bath_entanglement_negativity
        cluster_polarizations[cycle_index] = descriptor.cluster_polarizations_z
        jump_count_history[cycle_index] = trajectory.jump_count

        projected_system_state, keep_probability = _apply_conditioned_measurement_to_system_state(states[0], model)
        keep_probability_history[cycle_index] = keep_probability
        log_weight += float(np.log(max(keep_probability, 1e-30)))
        states = list(states)
        states[0] = projected_system_state
        if model.measurement_protocol.mode == "dephase" and model.measurement_protocol.dephasing_probability > 0.0:
            if rng.random() < model.measurement_protocol.dephasing_probability:
                states[0] = model.phase_flip_operator @ states[0]
        states[0] = _apply_reset_to_system_state(states[0], model, rng)
        states = tuple(states)

    return NonequilibriumTrajectoryResult(
        states=states,
        log_weight=log_weight,
        keep_probability_history=keep_probability_history,
        pre_measurement_mean_sx=pre_mean_sx,
        pre_measurement_mean_sy=pre_mean_sy,
        pre_measurement_mean_sz=pre_mean_sz,
        pre_measurement_rho_0m1=pre_rho,
        bath_polarization_z=bath_polarization,
        bath_entropy_proxy=bath_entropy,
        bath_correlation_proxy=bath_correlation,
        cluster_polarization_z=cluster_polarizations,
        jump_count_history=jump_count_history,
        bath_entanglement_negativity=bath_entanglement,
    )


def run_clustered_breuer_cycle_ensemble(
    model: NonequilibriumBathModel,
    *,
    n_cycles: int,
    n_samples: int,
    seed: int,
    solver: str = "jump",
    workers: int = 1,
    exact_anchor: bool = False,
    exact_n_bath_max: int = 4,
) -> NonequilibriumCycleEnsembleResult:
    if workers != 1:
        raise ValueError("workers > 1 is not yet supported for the nonequilibrium cycle ensemble.")

    seed_sequence = np.random.SeedSequence(seed)
    sample_seeds = [int(child.generate_state(1, dtype=np.uint32)[0]) for child in seed_sequence.spawn(n_samples)]
    trajectories = [
        run_nonequilibrium_trajectory(model, np.random.default_rng(sample_seed), n_cycles=n_cycles, solver=solver)
        for sample_seed in sample_seeds
    ]

    cycle_indices = np.arange(1, n_cycles + 1, dtype=int)
    pre_sx = np.stack([trajectory.pre_measurement_mean_sx for trajectory in trajectories], axis=0)
    pre_sy = np.stack([trajectory.pre_measurement_mean_sy for trajectory in trajectories], axis=0)
    pre_sz = np.stack([trajectory.pre_measurement_mean_sz for trajectory in trajectories], axis=0)
    pre_rho = np.stack([trajectory.pre_measurement_rho_0m1 for trajectory in trajectories], axis=0)
    bath_polarization = np.stack([trajectory.bath_polarization_z for trajectory in trajectories], axis=0)
    bath_entropy = np.stack([trajectory.bath_entropy_proxy for trajectory in trajectories], axis=0)
    bath_correlation = np.stack([trajectory.bath_correlation_proxy for trajectory in trajectories], axis=0)
    bath_entanglement = np.stack([trajectory.bath_entanglement_negativity for trajectory in trajectories], axis=0)
    cluster_polarization = np.stack([trajectory.cluster_polarization_z for trajectory in trajectories], axis=0)
    keep_probability = np.stack([trajectory.keep_probability_history for trajectory in trajectories], axis=0)
    jump_count = np.stack([trajectory.jump_count_history for trajectory in trajectories], axis=0)

    log_weights_after_cycle = np.zeros((n_samples, n_cycles), dtype=float)
    running_log_weights = np.zeros(n_samples, dtype=float)
    for cycle_index in range(n_cycles):
        running_log_weights = running_log_weights + np.log(np.clip(keep_probability[:, cycle_index], 1e-30, None))
        log_weights_after_cycle[:, cycle_index] = running_log_weights

    weighted_pre_sx = np.zeros(n_cycles)
    weighted_pre_sy = np.zeros(n_cycles)
    weighted_pre_sz = np.zeros(n_cycles)
    weighted_pre_rho = np.zeros(n_cycles, dtype=np.complex128)
    weighted_bath_polarization = np.zeros(n_cycles)
    weighted_bath_entropy = np.zeros(n_cycles)
    weighted_bath_correlation = np.zeros(n_cycles)
    weighted_bath_entanglement = np.zeros(n_cycles)
    weighted_cluster_polarization = np.zeros((n_cycles, cluster_polarization.shape[2]))
    effective_sample_size = np.zeros(n_cycles)

    for cycle_index in range(n_cycles):
        entering_weights = np.zeros(n_samples, dtype=float) if cycle_index == 0 else log_weights_after_cycle[:, cycle_index - 1]
        weighted_pre_sx[cycle_index] = float(_weighted_statistics(pre_sx[:, cycle_index, None], entering_weights)[0])
        weighted_pre_sy[cycle_index] = float(_weighted_statistics(pre_sy[:, cycle_index, None], entering_weights)[0])
        weighted_pre_sz[cycle_index] = float(_weighted_statistics(pre_sz[:, cycle_index, None], entering_weights)[0])
        weighted_pre_rho[cycle_index] = complex(_weighted_statistics(pre_rho[:, cycle_index, None], entering_weights)[0])
        weighted_bath_polarization[cycle_index] = float(
            _weighted_statistics(bath_polarization[:, cycle_index, None], log_weights_after_cycle[:, cycle_index])[0]
        )
        weighted_bath_entropy[cycle_index] = float(
            _weighted_statistics(bath_entropy[:, cycle_index, None], log_weights_after_cycle[:, cycle_index])[0]
        )
        weighted_bath_correlation[cycle_index] = float(
            _weighted_statistics(bath_correlation[:, cycle_index, None], log_weights_after_cycle[:, cycle_index])[0]
        )
        weighted_bath_entanglement[cycle_index] = float(
            _weighted_statistics(bath_entanglement[:, cycle_index, None], log_weights_after_cycle[:, cycle_index])[0]
        )
        weighted_cluster_polarization[cycle_index] = _weighted_statistics(
            cluster_polarization[:, cycle_index, :],
            log_weights_after_cycle[:, cycle_index],
        )
        effective_sample_size[cycle_index] = _effective_sample_size(log_weights_after_cycle[:, cycle_index])

    exact_coherence = None
    exact_bath_polarization = None
    exact_keep_probability = None
    if exact_anchor and model.measurement_protocol.mode == "conditioned_projective" and model.n_bath <= exact_n_bath_max:
        exact = run_exact_nonequilibrium_cycles(model, n_cycles=n_cycles, max_n_bath=exact_n_bath_max)
        exact_coherence = exact.pre_measurement_coherence
        exact_bath_polarization = exact.post_cycle_bath_polarization_z
        exact_keep_probability = exact.keep_probability

    return NonequilibriumCycleEnsembleResult(
        n_samples=n_samples,
        cycle_indices=cycle_indices,
        pre_measurement_mean_sx=weighted_pre_sx,
        pre_measurement_mean_sy=weighted_pre_sy,
        pre_measurement_mean_sz=weighted_pre_sz,
        pre_measurement_rho_0m1=weighted_pre_rho,
        pre_measurement_coherence=np.asarray(coherence_amplitude_from_density_element(weighted_pre_rho), dtype=float),
        post_cycle_bath_polarization_z=weighted_bath_polarization,
        post_cycle_bath_entropy_proxy=weighted_bath_entropy,
        post_cycle_bath_correlation_proxy=weighted_bath_correlation,
        post_cycle_cluster_polarizations_z=weighted_cluster_polarization,
        mean_keep_probability=np.mean(keep_probability, axis=0),
        effective_sample_size=effective_sample_size,
        mean_jump_count=np.mean(jump_count, axis=0),
        post_cycle_bath_entanglement_negativity=weighted_bath_entanglement,
        exact_pre_measurement_coherence=exact_coherence,
        exact_post_cycle_bath_polarization_z=exact_bath_polarization,
        exact_keep_probability=exact_keep_probability,
    )


def _compute_nv_linear_entropy(full_state: np.ndarray, nv_dim: int, bath_dim: int) -> float:
    """Compute the linear entropy of the NV reduced density matrix.

    For a product state the entropy is 0; for a maximally entangled
    NV-bath state it approaches 1 - 1/nv_dim.
    """
    norm_sq = float(np.real(full_state.conj() @ full_state))
    if norm_sq < 1e-30:
        return 0.0
    mat = full_state.reshape(nv_dim, bath_dim)
    rho_nv = (mat @ mat.conj().T) / norm_sq
    purity = float(np.real(np.trace(rho_nv @ rho_nv)))
    return max(0.0, 1.0 - purity)


def _measurement_basis_index(model: NonequilibriumBathModel) -> int:
    label = model.measurement_protocol.kept_outcome_label
    if label == "ms+1":
        return 0
    if label == "ms0":
        return 1
    if label == "ms-1":
        return 2
    raise ValueError(f"Unsupported measurement outcome label {label!r}.")


def run_exact_nonequilibrium_cycles(
    model: NonequilibriumBathModel,
    *,
    n_cycles: int,
    max_n_bath: int = 4,
) -> ExactNonequilibriumCycleResult:
    if model.measurement_protocol.mode != "conditioned_projective":
        raise ValueError("Exact nonequilibrium cycle propagation currently supports conditioned projective measurement only.")
    if model.n_bath > max_n_bath:
        raise ValueError(f"Exact nonequilibrium cycle propagation is limited to n_bath <= {max_n_bath}.")

    interacting_model = model.interacting_model
    measurement_index = _measurement_basis_index(model)
    bath_state = model.initial_bath_state.copy()

    cycle_indices = np.arange(1, n_cycles + 1, dtype=int)
    pre_sx = np.zeros(n_cycles)
    pre_sy = np.zeros(n_cycles)
    pre_sz = np.zeros(n_cycles)
    pre_rho = np.zeros(n_cycles, dtype=np.complex128)
    pre_coherence = np.zeros(n_cycles)
    post_bath_polarization = np.zeros(n_cycles)
    post_bath_entropy = np.zeros(n_cycles)
    post_bath_correlation = np.zeros(n_cycles)
    post_bath_entanglement = np.zeros(n_cycles)
    post_three_tangle = np.zeros(n_cycles) if model.n_bath == 3 else None
    post_min_bip_neg = np.zeros(n_cycles) if model.n_bath >= 3 else None
    post_cluster_polarization = np.zeros((n_cycles, len(interacting_model.clusters)))
    keep_probability = np.zeros(n_cycles)
    nv_bath_entropy = np.zeros(n_cycles)
    cumulative_log_probability = 0.0

    nv_dim = 3  # NV spin-1
    bath_dim = 2 ** model.n_bath

    for cycle_index in range(n_cycles):
        full_initial_state = np.kron(model.prepare_state, bath_state)
        exact = propagate_exact_interacting_observables(
            interacting_model,
            max_n_bath=max_n_bath,
            max_cpmg_n_bath=max_n_bath,
            initial_state=full_initial_state,
        )
        pre_sx[cycle_index] = exact.mean_sx[-1]
        pre_sy[cycle_index] = exact.mean_sy[-1]
        pre_sz[cycle_index] = exact.mean_sz[-1]
        pre_rho[cycle_index] = exact.rho_0m1[-1]
        pre_coherence[cycle_index] = exact.coherence_0m1[-1]

        # NV-bath entanglement before measurement
        nv_bath_entropy[cycle_index] = _compute_nv_linear_entropy(
            exact.final_state, nv_dim, bath_dim
        )

        reshaped = exact.final_state.reshape(3, -1)
        kept_component = reshaped[measurement_index]
        probability = float(np.real(kept_component.conj() @ kept_component) / max(exact.final_state_norm**2, 1e-30))
        probability = max(probability, 1e-30)
        keep_probability[cycle_index] = probability
        cumulative_log_probability += float(np.log(probability))
        bath_state = kept_component.astype(np.complex128, copy=True)
        bath_norm = float(np.linalg.norm(bath_state))
        if bath_norm > 1e-30:
            bath_state = bath_state / bath_norm

        descriptor = compute_bath_state_descriptor_from_bath_state(bath_state, interacting_model)
        post_bath_polarization[cycle_index] = descriptor.total_polarization_z
        post_bath_entropy[cycle_index] = descriptor.mean_linear_entropy_proxy
        post_bath_correlation[cycle_index] = descriptor.correlation_weight_proxy
        post_bath_entanglement[cycle_index] = descriptor.bath_entanglement_negativity
        if post_three_tangle is not None and descriptor.three_tangle is not None:
            post_three_tangle[cycle_index] = descriptor.three_tangle
        if post_min_bip_neg is not None:
            post_min_bip_neg[cycle_index] = descriptor.min_bipartite_negativity
        post_cluster_polarization[cycle_index] = descriptor.cluster_polarizations_z

    return ExactNonequilibriumCycleResult(
        cycle_indices=cycle_indices,
        pre_measurement_mean_sx=pre_sx,
        pre_measurement_mean_sy=pre_sy,
        pre_measurement_mean_sz=pre_sz,
        pre_measurement_rho_0m1=pre_rho,
        pre_measurement_coherence=pre_coherence,
        post_cycle_bath_polarization_z=post_bath_polarization,
        post_cycle_bath_entropy_proxy=post_bath_entropy,
        post_cycle_bath_correlation_proxy=post_bath_correlation,
        post_cycle_cluster_polarizations_z=post_cluster_polarization,
        post_cycle_bath_entanglement_negativity=post_bath_entanglement,
        keep_probability=keep_probability,
        cumulative_log_success_probability=cumulative_log_probability,
        final_bath_state=bath_state,
        nv_bath_linear_entropy=nv_bath_entropy,
        post_cycle_three_tangle=post_three_tangle,
        post_cycle_min_bipartite_negativity=post_min_bip_neg,
    )
