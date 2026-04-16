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


def compute_bath_state_descriptor_from_bath_dm(
    rho_bath: np.ndarray,
    model: InteractingBathModel,
) -> BathStateDescriptor:
    """Compute bath state descriptor from a (possibly mixed) bath density matrix."""
    n_bath = model.n_bath
    spin_polarizations = []
    spin_entropies = []
    cluster_polarizations = []
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    for cluster in model.clusters:
        cluster_spin_polarizations = []
        for spin_index in cluster.spin_indices:
            rho_tensor = rho_bath.reshape((2,) * (2 * n_bath))
            trace_over = [i for i in range(n_bath) if i != spin_index]
            for offset, idx in enumerate(sorted(trace_over, reverse=True)):
                bra_axis = idx
                ket_axis = idx + n_bath - offset
                rho_tensor = np.trace(rho_tensor, axis1=bra_axis, axis2=ket_axis)
            rho_spin = rho_tensor.reshape(2, 2)
            polarization = float(np.real(np.trace(rho_spin @ sigma_z)))
            cluster_spin_polarizations.append(polarization)
            spin_polarizations.append(polarization)
            purity = float(np.real(np.trace(rho_spin @ rho_spin)))
            spin_entropies.append(max(0.0, 1.0 - purity))
        cluster_polarizations.append(float(np.mean(cluster_spin_polarizations)))
    mean_entropy = float(np.mean(spin_entropies)) if spin_entropies else 0.0
    mean_negativity = _compute_mean_negativity_from_bath_dm(rho_bath, n_bath)
    return BathStateDescriptor(
        total_polarization_z=float(np.mean(spin_polarizations)) if spin_polarizations else 0.0,
        cluster_polarizations_z=np.array(cluster_polarizations, dtype=float),
        mean_linear_entropy_proxy=mean_entropy,
        correlation_weight_proxy=mean_entropy,
        bath_entanglement_negativity=mean_negativity,
        three_tangle=None,  # three-tangle not defined for mixed states
        min_bipartite_negativity=0.0,  # would need mixed-state generalization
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
    """Exact cycle propagation with conditioned projective measurement.

    Uses density-matrix propagation to correctly handle partial reset
    (reset_probability < 1.0).  At p=1.0 the NV starts each cycle in
    |prep><prep| (pure), reproducing the old pure-state solver results.
    At 0 < p < 1.0 the NV starts in the mixed state
        rho_NV = p |prep><prep| + (1-p) |meas><meas|
    where |meas> is the kept measurement outcome eigenstate (e.g. |0>).
    """
    if model.measurement_protocol.mode != "conditioned_projective":
        raise ValueError("Exact nonequilibrium cycle propagation currently supports conditioned projective measurement only.")
    if model.n_bath > max_n_bath:
        raise ValueError(f"Exact nonequilibrium cycle propagation is limited to n_bath <= {max_n_bath}.")

    from scipy.linalg import expm

    interacting_model = model.interacting_model
    measurement_index = _measurement_basis_index(model)
    reset_probability = model.reset_protocol.reset_probability

    nv_dim = 3  # NV spin-1
    bath_dim = 2 ** model.n_bath
    full_dim = nv_dim * bath_dim

    # State-vector fast path: when reset_probability ~1.0, the bath state
    # stays pure throughout (product → unitary → pure → projection → pure).
    # This replaces O(dim³) density-matrix matmuls with O(dim²) matvecs.
    use_statevector = (reset_probability >= 1.0 - 1e-12)

    # Build the measurement-outcome NV eigenstate (e.g. |ms0>)
    nv_meas_state = np.zeros(nv_dim, dtype=np.complex128)
    nv_meas_state[measurement_index] = 1.0

    # Initial bath state
    if use_statevector:
        bath_vec = model.initial_bath_state.copy().astype(np.complex128)
    else:
        bath_dm = np.outer(model.initial_bath_state, model.initial_bath_state.conj())

    # Build unitary and pulse operators once
    H_full = build_full_interacting_hamiltonian(interacting_model)
    dt = interacting_model.dt
    n_steps = interacting_model.n_steps
    hbar = interacting_model.hbar

    pulse_op = None
    seq = interacting_model.sequence_name
    if seq != "ramsey":
        pulse_op = _full_system_pulse(interacting_model)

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

    system_ops = interacting_model.system_ops

    # Only build full-system observable operators for the DM path
    if not use_statevector:
        identity_bath = np.eye(bath_dim, dtype=np.complex128)
        sx_full = np.kron(system_ops[0], identity_bath)
        sy_full = np.kron(system_ops[1], identity_bath)
        sz_full = np.kron(system_ops[2], identity_bath)

    # Precompute sequence unitaries — use direct expm for total time
    # to avoid redundant matrix_power calls.
    if seq == "ramsey":
        _U_total = expm(-1.0j / hbar * H_full * (dt * n_steps))
    elif seq == "hahn":
        _half_steps = n_steps // 2
        _U_half = expm(-1.0j / hbar * H_full * (dt * _half_steps))
        _remaining = n_steps - _half_steps
        _U_rest = expm(-1.0j / hbar * H_full * (dt * _remaining))
    else:
        # CPMG-N: N equally spaced pi-pulses
        _n_pulses = 1
        if seq.startswith("cpmg-"):
            _n_pulses = int(seq.split("-")[1])
        _segment_steps = n_steps // (2 * _n_pulses)
        _U_seg = expm(-1.0j / hbar * H_full * (dt * _segment_steps))
        _U_cpmg_blocks = []
        for _p_idx in range(_n_pulses):
            _steps_this = (
                2 * _segment_steps
                if _p_idx < _n_pulses - 1
                else (n_steps - (2 * _p_idx + 1) * _segment_steps)
            )
            _U_cpmg_blocks.append(expm(-1.0j / hbar * H_full * (dt * _steps_this)))

    if use_statevector:
        # ---- STATE-VECTOR FAST PATH (pure bath state throughout) ----
        for cycle_index in range(n_cycles):
            # Build full initial state vector: |prep> ⊗ |bath>
            psi = np.kron(model.prepare_state, bath_vec)

            # Time evolution: U|psi> (matvec, O(dim²) instead of O(dim³))
            if seq == "ramsey":
                psi = _U_total @ psi
            elif seq == "hahn":
                psi = _U_half @ psi
                psi = pulse_op @ psi
                psi = _U_rest @ psi
            else:
                psi = _U_seg @ psi
                for _p_idx in range(_n_pulses):
                    psi = pulse_op @ psi
                    psi = _U_cpmg_blocks[_p_idx] @ psi

            # Pre-measurement observables via (3, bath_dim) reshape
            psi_mat = psi.reshape(nv_dim, bath_dim)

            # NV expectations: <S_x> = psi† (S_x ⊗ I) psi
            # = sum_{a,b} psi_mat[a,:]* S_x[a,b] psi_mat[b,:]
            # Efficiently: trace(psi_mat.conj().T @ S_x @ psi_mat) summed over bath
            for op_idx, (arr, op) in enumerate(zip(
                [pre_sx, pre_sy, pre_sz],
                [system_ops[0], system_ops[1], system_ops[2]],
            )):
                # op is (3,3), psi_mat is (3, bath_dim)
                op_psi = op @ psi_mat  # (3, bath_dim)
                arr[cycle_index] = float(np.real(np.sum(psi_mat.conj() * op_psi)))

            # NV reduced density matrix: rho_NV = psi_mat @ psi_mat†
            rho_nv_reduced = psi_mat @ psi_mat.conj().T  # (3,3)
            pre_rho[cycle_index] = rho_nv_reduced[1, 2]
            pre_coherence[cycle_index] = float(np.abs(rho_nv_reduced[1, 2]))

            # NV-bath entanglement (linear entropy)
            rho_nv_purity = float(np.real(np.trace(rho_nv_reduced @ rho_nv_reduced)))
            nv_bath_entropy[cycle_index] = max(0.0, 1.0 - rho_nv_purity)

            # Conditioned measurement: project onto |meas> and extract bath vector
            bath_vec_unnorm = psi_mat[measurement_index, :].copy()
            prob = float(np.real(bath_vec_unnorm.conj() @ bath_vec_unnorm))
            prob = max(prob, 1e-30)
            keep_probability[cycle_index] = prob
            cumulative_log_probability += float(np.log(prob))
            bath_vec = bath_vec_unnorm / np.sqrt(prob)

            # Bath observables from state vector
            post_bath_polarization[cycle_index] = _bath_polarization_from_vec(bath_vec, model.n_bath)
            post_bath_entropy[cycle_index] = _bath_entropy_from_vec(bath_vec, model.n_bath)
            post_bath_correlation[cycle_index] = post_bath_entropy[cycle_index]
            post_bath_entanglement[cycle_index] = _compute_mean_entanglement_negativity_from_bath_state(bath_vec, model.n_bath)

            # Three-tangle and min bipartite negativity directly from state vector
            if post_three_tangle is not None:
                post_three_tangle[cycle_index] = _three_tangle(bath_vec)
            if post_min_bip_neg is not None:
                post_min_bip_neg[cycle_index] = _min_bipartite_negativity(bath_vec, model.n_bath)

            # Cluster polarizations from state vector
            for cl_idx, cluster in enumerate(interacting_model.clusters):
                cl_pols = []
                for spin_index in cluster.spin_indices:
                    rho_spin = _single_spin_density_from_bath_state(bath_vec, spin_index, model.n_bath)
                    sigma_z_mat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
                    cl_pols.append(float(np.real(np.trace(rho_spin @ sigma_z_mat))))
                post_cluster_polarization[cycle_index, cl_idx] = float(np.mean(cl_pols))

        final_state = bath_vec
    else:
        # ---- DENSITY-MATRIX PATH (mixed bath state for p < 1) ----
        for cycle_index in range(n_cycles):
            # Build full initial state: rho_NV ⊗ rho_bath
            rho_nv = reset_probability * np.outer(model.prepare_state, model.prepare_state.conj())
            if reset_probability < 1.0:
                rho_nv += (1.0 - reset_probability) * np.outer(nv_meas_state, nv_meas_state.conj())
            rho_full = np.kron(rho_nv, bath_dm)

            # Time evolution: U rho U† (using precomputed unitaries)
            if seq == "ramsey":
                rho_full = _U_total @ rho_full @ _U_total.conj().T
            elif seq == "hahn":
                rho_full = _U_half @ rho_full @ _U_half.conj().T
                rho_full = pulse_op @ rho_full @ pulse_op.conj().T
                rho_full = _U_rest @ rho_full @ _U_rest.conj().T
            else:
                rho_full = _U_seg @ rho_full @ _U_seg.conj().T
                for _p_idx in range(_n_pulses):
                    rho_full = pulse_op @ rho_full @ pulse_op.conj().T
                    rho_full = _U_cpmg_blocks[_p_idx] @ rho_full @ _U_cpmg_blocks[_p_idx].conj().T

            # Pre-measurement observables
            pre_sx[cycle_index] = float(np.real(np.trace(rho_full @ sx_full)))
            pre_sy[cycle_index] = float(np.real(np.trace(rho_full @ sy_full)))
            pre_sz[cycle_index] = float(np.real(np.trace(rho_full @ sz_full)))
            rho_nv_reduced = rho_full.reshape(nv_dim, bath_dim, nv_dim, bath_dim)
            rho_nv_reduced = np.trace(rho_nv_reduced, axis1=1, axis2=3)
            pre_rho[cycle_index] = rho_nv_reduced[1, 2]
            pre_coherence[cycle_index] = float(np.abs(rho_nv_reduced[1, 2]))

            # NV-bath entanglement (linear entropy)
            rho_nv_purity = float(np.real(np.trace(rho_nv_reduced @ rho_nv_reduced)))
            nv_bath_entropy[cycle_index] = max(0.0, 1.0 - rho_nv_purity)

            # Conditioned measurement
            rho_reshaped = rho_full.reshape(nv_dim, bath_dim, nv_dim, bath_dim)
            bath_dm_unnorm = rho_reshaped[measurement_index, :, measurement_index, :].copy()
            probability = float(np.real(np.trace(bath_dm_unnorm)))
            probability = max(probability, 1e-30)
            keep_probability[cycle_index] = probability
            cumulative_log_probability += float(np.log(probability))
            bath_dm = bath_dm_unnorm / probability

            # Bath observables from density matrix
            post_bath_polarization[cycle_index] = _bath_polarization_from_dm(bath_dm, model.n_bath)
            post_bath_entropy[cycle_index] = _bath_entropy_from_dm(bath_dm, model.n_bath)
            post_bath_correlation[cycle_index] = post_bath_entropy[cycle_index]
            post_bath_entanglement[cycle_index] = _compute_mean_negativity_from_bath_dm(bath_dm, model.n_bath)

            # Three-tangle and min bipartite negativity
            if post_three_tangle is not None:
                post_three_tangle[cycle_index] = float('nan')
            if post_min_bip_neg is not None:
                post_min_bip_neg[cycle_index] = float('nan')

            # Cluster polarizations
            for cl_idx, cluster in enumerate(interacting_model.clusters):
                cl_pols = []
                for spin_index in cluster.spin_indices:
                    rho_tensor = bath_dm.reshape((2,) * (2 * model.n_bath))
                    trace_over = [i for i in range(model.n_bath) if i != spin_index]
                    for offset, idx in enumerate(sorted(trace_over, reverse=True)):
                        bra_axis = idx
                        ket_axis = idx + model.n_bath - offset
                        rho_tensor = np.trace(rho_tensor, axis1=bra_axis, axis2=ket_axis)
                    rho_spin = rho_tensor.reshape(2, 2)
                    sigma_z_mat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
                    cl_pols.append(float(np.real(np.trace(rho_spin @ sigma_z_mat))))
                post_cluster_polarization[cycle_index, cl_idx] = float(np.mean(cl_pols))

        final_state = bath_dm.reshape(-1)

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
        final_bath_state=final_state,
        nv_bath_linear_entropy=nv_bath_entropy,
        post_cycle_three_tangle=post_three_tangle,
        post_cycle_min_bipartite_negativity=post_min_bip_neg,
    )


def _two_spin_reduced_density_from_dm(
    rho: np.ndarray, i: int, j: int, n_sites: int
) -> np.ndarray:
    """Partial trace a density matrix to 4x4 for spins i and j."""
    dim = 2 ** n_sites
    assert rho.shape == (dim, dim)
    rho_tensor = rho.reshape((2,) * (2 * n_sites))
    # Contract all indices except i, j on both bra and ket sides
    keep = [i, j]
    trace_over = [k for k in range(n_sites) if k not in keep]
    # For a density matrix rho[a0,a1,...,b0,b1,...], trace over indices not in keep
    # by contracting a_k with b_k for each k in trace_over
    for offset, k in enumerate(sorted(trace_over, reverse=True)):
        bra_axis = k
        ket_axis = k + n_sites - offset
        rho_tensor = np.trace(rho_tensor, axis1=bra_axis, axis2=ket_axis)
        n_sites_remaining = n_sites - offset - 1
    # Now we have a tensor of shape (2,2,2,2) for spins i,j on bra and ket
    # Reorder to get i-bra, j-bra, i-ket, j-ket
    remaining_bra = sorted(keep)
    # The axes are now: bra indices for remaining spins, then ket indices
    # Map i,j to 0,1 in the remaining tensor
    idx_i = remaining_bra.index(i)
    idx_j = remaining_bra.index(j)
    # Shape is (2,2,2,2): bra_idx_0, bra_idx_1, ket_idx_0, ket_idx_1
    # We want bra_i, bra_j first, then ket_i, ket_j
    axes = [idx_i, idx_j, 2 + idx_i, 2 + idx_j]
    rho_tensor = np.transpose(rho_tensor, axes)
    return rho_tensor.reshape(4, 4)


def _compute_mean_negativity_from_bath_dm(
    rho_bath: np.ndarray, n_bath: int
) -> float:
    """Mean pairwise entanglement negativity from a mixed-state bath density matrix."""
    if n_bath < 2:
        return 0.0
    negativities = []
    for i in range(n_bath):
        for j in range(i + 1, n_bath):
            rho_ij = _two_spin_reduced_density_from_dm(rho_bath, i, j, n_bath)
            negativities.append(_partial_transpose_negativity(rho_ij))
    return float(np.mean(negativities))


def _bath_polarization_from_vec(bath_vec: np.ndarray, n_bath: int) -> float:
    """Mean Z-polarization from a pure bath state vector."""
    if n_bath < 1:
        return 0.0
    norm_sq = float(np.real(bath_vec.conj() @ bath_vec))
    if norm_sq < 1e-30:
        return 0.0
    tensor = bath_vec.reshape((2,) * n_bath)
    polarizations = []
    for k in range(n_bath):
        moved = np.moveaxis(tensor, k, 0).reshape(2, -1)
        probs = np.sum(np.abs(moved) ** 2, axis=1)  # (2,)
        pol_k = float((probs[0] - probs[1]) / norm_sq)
        polarizations.append(pol_k)
    return float(np.mean(polarizations))


def _bath_entropy_from_vec(bath_vec: np.ndarray, n_bath: int) -> float:
    """Mean single-spin linear entropy from a pure bath state vector."""
    if n_bath < 1:
        return 0.0
    entropies = []
    for k in range(n_bath):
        rho_spin = _single_spin_density_from_bath_state(bath_vec, k, n_bath)
        purity = float(np.real(np.trace(rho_spin @ rho_spin)))
        entropies.append(max(0.0, 1.0 - purity))
    return float(np.mean(entropies))


def _bath_polarization_from_dm(rho_bath: np.ndarray, n_bath: int) -> float:
    """Mean Z-polarization from a bath density matrix."""
    if n_bath < 1:
        return 0.0
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    identity = np.eye(2, dtype=np.complex128)
    polarizations = []
    for k in range(n_bath):
        ops = [identity] * n_bath
        ops[k] = sigma_z
        sz_full = ops[0]
        for op in ops[1:]:
            sz_full = np.kron(sz_full, op)
        polarizations.append(float(np.real(np.trace(rho_bath @ sz_full))))
    return float(np.mean(polarizations))


def _bath_entropy_from_dm(rho_bath: np.ndarray, n_bath: int) -> float:
    """Mean single-spin linear entropy from a bath density matrix."""
    if n_bath < 1:
        return 0.0
    identity = np.eye(2, dtype=np.complex128)
    entropies = []
    for k in range(n_bath):
        # Partial trace to single spin k
        rho_tensor = rho_bath.reshape((2,) * (2 * n_bath))
        trace_over = [i for i in range(n_bath) if i != k]
        for offset, idx in enumerate(sorted(trace_over, reverse=True)):
            bra_axis = idx
            ket_axis = idx + n_bath - offset
            rho_tensor = np.trace(rho_tensor, axis1=bra_axis, axis2=ket_axis)
        rho_spin = rho_tensor.reshape(2, 2)
        purity = float(np.real(np.trace(rho_spin @ rho_spin)))
        entropies.append(max(0.0, 1.0 - purity))
    return float(np.mean(entropies))


def run_exact_unconditional_cycles(
    model: NonequilibriumBathModel,
    *,
    n_cycles: int,
    max_n_bath: int = 4,
) -> ExactNonequilibriumCycleResult:
    """Exact cycle propagation with unconditional measurement (trace over NV outcomes).

    After evolution, decomposes |psi> into NV eigenstates |m><m|psi>,
    computes rho_bath = sum_m |chi_m><chi_m| (normalized), then propagates
    rho_bath as the initial bath state for the next cycle.
    """
    if model.n_bath > max_n_bath:
        raise ValueError(f"Exact unconditional cycle propagation is limited to n_bath <= {max_n_bath}.")

    interacting_model = model.interacting_model
    bath_state = model.initial_bath_state.copy()
    # Start with a pure-state bath density matrix
    bath_dm = np.outer(bath_state, bath_state.conj())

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
    post_cluster_polarization = np.zeros((n_cycles, len(interacting_model.clusters)))
    keep_probability = np.ones(n_cycles)  # unconditional: always 1.0
    nv_bath_entropy = np.zeros(n_cycles)

    nv_dim = 3  # NV spin-1
    bath_dim = 2 ** model.n_bath
    full_dim = nv_dim * bath_dim

    from scipy.linalg import expm

    H_full = build_full_interacting_hamiltonian(interacting_model)
    dt = interacting_model.dt
    n_steps = interacting_model.n_steps
    U_step = expm(-1.0j / interacting_model.hbar * H_full * dt)

    # Build pulse operator if needed
    pulse_op = None
    seq = interacting_model.sequence_name
    if seq != "ramsey":
        pulse_op = _full_system_pulse(interacting_model)

    for cycle_index in range(n_cycles):
        # Build full initial state: rho_full = |psi_NV><psi_NV| x rho_bath
        rho_nv = np.outer(model.prepare_state, model.prepare_state.conj())
        rho_full = np.kron(rho_nv, bath_dm)

        # Time evolution: U rho U†
        # For pulse sequences, apply pulses at appropriate times
        if seq == "ramsey":
            U_total = np.linalg.matrix_power(U_step, n_steps)
            rho_full = U_total @ rho_full @ U_total.conj().T
        elif seq == "hahn":
            half_steps = n_steps // 2
            U_half = np.linalg.matrix_power(U_step, half_steps)
            rho_full = U_half @ rho_full @ U_half.conj().T
            rho_full = pulse_op @ rho_full @ pulse_op.conj().T
            remaining = n_steps - half_steps
            U_rest = np.linalg.matrix_power(U_step, remaining)
            rho_full = U_rest @ rho_full @ U_rest.conj().T
        else:
            # CPMG-N: N equally spaced pi-pulses
            n_pulses = 1
            if seq.startswith("cpmg-"):
                n_pulses = int(seq.split("-")[1])
            segment_steps = n_steps // (2 * n_pulses)
            U_seg = np.linalg.matrix_power(U_step, segment_steps)
            # First half-segment
            rho_full = U_seg @ rho_full @ U_seg.conj().T
            for p in range(n_pulses):
                rho_full = pulse_op @ rho_full @ pulse_op.conj().T
                steps_this = 2 * segment_steps if p < n_pulses - 1 else (n_steps - (2 * p + 1) * segment_steps)
                U_this = np.linalg.matrix_power(U_step, steps_this)
                rho_full = U_this @ rho_full @ U_this.conj().T

        # Extract pre-measurement observables from rho_full
        system_ops = interacting_model.system_ops
        identity_bath_mat = np.eye(bath_dim, dtype=np.complex128)
        sx_full = np.kron(system_ops[0], identity_bath_mat)
        sy_full = np.kron(system_ops[1], identity_bath_mat)
        sz_full = np.kron(system_ops[2], identity_bath_mat)
        pre_sx[cycle_index] = float(np.real(np.trace(rho_full @ sx_full)))
        pre_sy[cycle_index] = float(np.real(np.trace(rho_full @ sy_full)))
        pre_sz[cycle_index] = float(np.real(np.trace(rho_full @ sz_full)))
        # Coherence element rho_{0,-1} in NV basis
        rho_nv_reduced = rho_full.reshape(nv_dim, bath_dim, nv_dim, bath_dim)
        rho_nv_reduced = np.trace(rho_nv_reduced, axis1=1, axis2=3)  # (3,3) NV density matrix
        pre_rho[cycle_index] = rho_nv_reduced[1, 2]  # ms=0 to ms=-1 element
        pre_coherence[cycle_index] = float(np.abs(rho_nv_reduced[1, 2]))

        # NV-bath entanglement (linear entropy of NV reduced state)
        rho_nv_purity = float(np.real(np.trace(rho_nv_reduced @ rho_nv_reduced)))
        nv_bath_entropy[cycle_index] = max(0.0, 1.0 - rho_nv_purity)

        # Unconditional measurement: trace over NV
        # rho_bath = Tr_NV(rho_full) = sum_m <m|rho_full|m>
        bath_dm = np.zeros((bath_dim, bath_dim), dtype=np.complex128)
        rho_reshaped = rho_full.reshape(nv_dim, bath_dim, nv_dim, bath_dim)
        for m in range(nv_dim):
            bath_dm += rho_reshaped[m, :, m, :]
        # Normalize
        tr = float(np.real(np.trace(bath_dm)))
        if tr > 1e-30:
            bath_dm = bath_dm / tr

        # Compute bath observables from density matrix
        post_bath_polarization[cycle_index] = _bath_polarization_from_dm(bath_dm, model.n_bath)
        post_bath_entropy[cycle_index] = _bath_entropy_from_dm(bath_dm, model.n_bath)
        post_bath_correlation[cycle_index] = post_bath_entropy[cycle_index]
        post_bath_entanglement[cycle_index] = _compute_mean_negativity_from_bath_dm(bath_dm, model.n_bath)

        # Cluster polarizations (use single-spin traces)
        for cl_idx, cluster in enumerate(interacting_model.clusters):
            cl_pols = []
            for spin_index in cluster.spin_indices:
                # Trace out everything except spin_index from bath_dm
                rho_tensor = bath_dm.reshape((2,) * (2 * model.n_bath))
                trace_over = [i for i in range(model.n_bath) if i != spin_index]
                for offset, idx in enumerate(sorted(trace_over, reverse=True)):
                    bra_axis = idx
                    ket_axis = idx + model.n_bath - offset
                    rho_tensor = np.trace(rho_tensor, axis1=bra_axis, axis2=ket_axis)
                rho_spin = rho_tensor.reshape(2, 2)
                sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
                cl_pols.append(float(np.real(np.trace(rho_spin @ sigma_z))))
            post_cluster_polarization[cycle_index, cl_idx] = float(np.mean(cl_pols))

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
        cumulative_log_success_probability=0.0,
        final_bath_state=bath_dm.reshape(-1),  # flatten for compatibility
        nv_bath_linear_entropy=nv_bath_entropy,
        post_cycle_three_tangle=None,
        post_cycle_min_bipartite_negativity=None,
    )


def run_exact_no_measurement_cycles(
    model: NonequilibriumBathModel,
    *,
    n_cycles: int,
    max_n_bath: int = 4,
) -> ExactNonequilibriumCycleResult:
    """Exact cycle propagation with no measurement — just reset NV and re-prepare.

    The bath state remains the full reduced state from tracing out NV,
    but there is no measurement back-action (no projection, no conditioning).
    Equivalent to unconditional measurement followed by state reset.
    """
    # Reuse unconditional cycles — they already trace over NV outcomes
    return run_exact_unconditional_cycles(
        model, n_cycles=n_cycles, max_n_bath=max_n_bath,
    )
