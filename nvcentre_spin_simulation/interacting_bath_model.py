"""Interacting NV + 13C bath model with deterministic bath clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .cluster_partition import ClusterPartition, build_cluster_partition
from .constants import dipolar_prefactor_nuclear_nuclear
from .nv_bath_model import NVBathModel, build_nv_bath_model
from .operators import pauli_x, pauli_y, pauli_z
from .pulse_sequences import PulseSequence, build_pulse_sequence


@dataclass(frozen=True)
class InteractingChannel:
    left_factor: int
    right_factor: int
    left_op: np.ndarray
    right_op: np.ndarray
    label: str


@dataclass(frozen=True)
class BathCluster:
    cluster_id: int
    spin_indices: tuple[int, ...]
    hamiltonian: np.ndarray
    coupling_ops: tuple[np.ndarray, np.ndarray, np.ndarray]
    initial_state: np.ndarray
    embedded_spin_ops: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class InteractingBathModel:
    base_model: NVBathModel
    lambda_bb: float
    cluster_max_size: int
    pulse_sequence: PulseSequence
    bath_pair_couplings: np.ndarray
    partition: ClusterPartition
    clusters: tuple[BathCluster, ...]
    local_hamiltonians: tuple[np.ndarray, ...]
    initial_states: tuple[np.ndarray, ...]
    channels: tuple[InteractingChannel, ...]
    factor_labels: tuple[str, ...]
    nv_bath_coupling_scale: float = 1.0
    secular_approximation: bool = True
    full_dipolar_strengths: np.ndarray | None = None
    full_dipolar_dir_tensors: np.ndarray | None = None

    @property
    def dt(self) -> float:
        return self.base_model.dt

    @property
    def t_max(self) -> float:
        return self.base_model.t_max

    @property
    def hbar(self) -> float:
        return self.base_model.hbar

    @property
    def n_steps(self) -> int:
        return self.base_model.n_steps

    @property
    def n_bath(self) -> int:
        return self.base_model.n_bath

    @property
    def system_ops(self) -> list[np.ndarray]:
        return self.base_model.system_ops

    @property
    def nv_state_label(self) -> str:
        return self.base_model.nv_state_label

    @property
    def sequence_name(self) -> str:
        return self.pulse_sequence.name


def _kron_all(operators: list[np.ndarray]) -> np.ndarray:
    result = operators[0]
    for operator in operators[1:]:
        result = np.kron(result, operator)
    return result


def _embed_operator(operator: np.ndarray, site_index: int, n_sites: int) -> np.ndarray:
    identities = [np.eye(operator.shape[0], dtype=np.complex128) for _ in range(n_sites)]
    identities[site_index] = operator
    return _kron_all(identities)


def compute_secular_bath_couplings(
    positions: np.ndarray,
    *,
    lambda_bb: float = 1.0,
    freq_unit_hz: float = 1e9,
) -> np.ndarray:
    """Build the pairwise secular 13C-13C dipolar coupling matrix."""
    n_bath = positions.shape[0]
    couplings = np.zeros((n_bath, n_bath), dtype=float)
    for left in range(n_bath):
        for right in range(left + 1, n_bath):
            delta = positions[right] - positions[left]
            distance = float(np.linalg.norm(delta))
            direction_z = float(delta[2] / distance)
            prefactor = dipolar_prefactor_nuclear_nuclear(distance, unit_freq_hz=freq_unit_hz)
            coupling = lambda_bb * prefactor * (1.0 - 3.0 * direction_z**2)
            couplings[left, right] = coupling
            couplings[right, left] = coupling
    return couplings


def compute_full_dipolar_bath_couplings(
    positions: np.ndarray,
    *,
    lambda_bb: float = 1.0,
    freq_unit_hz: float = 1e9,
) -> tuple[np.ndarray, np.ndarray]:
    """Full dipolar 13C-13C coupling: returns (coupling_strengths, direction_tensors).

    coupling_strengths: (n_bath, n_bath) prefactor array
    direction_tensors: (n_bath, n_bath, 3, 3) direction cosine tensor
    """
    n_bath = positions.shape[0]
    couplings = np.zeros((n_bath, n_bath), dtype=float)
    dir_tensors = np.zeros((n_bath, n_bath, 3, 3), dtype=float)
    for left in range(n_bath):
        for right in range(left + 1, n_bath):
            delta = positions[right] - positions[left]
            distance = float(np.linalg.norm(delta))
            direction = delta / distance
            prefactor = dipolar_prefactor_nuclear_nuclear(distance, unit_freq_hz=freq_unit_hz)
            strength = lambda_bb * prefactor
            couplings[left, right] = strength
            couplings[right, left] = strength
            # Full dipolar tensor: T_ab = (3*n_a*n_b - delta_ab) for the direction-dependent part
            for a in range(3):
                for b in range(3):
                    dir_tensors[left, right, a, b] = 3.0 * direction[a] * direction[b] - (1.0 if a == b else 0.0)
                    dir_tensors[right, left, a, b] = dir_tensors[left, right, a, b]
    return couplings, dir_tensors


def _build_cluster(cluster_id: int, spin_indices: tuple[int, ...], base_model: NVBathModel, bath_pair_couplings: np.ndarray) -> BathCluster:
    n_sites = len(spin_indices)
    dim = 2 ** n_sites
    h_cluster = np.zeros((dim, dim), dtype=np.complex128)
    coupling_ops = [np.zeros((dim, dim), dtype=np.complex128) for _ in range(3)]
    embedded_spin_ops: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    ix = 0.5 * base_model.hbar * pauli_x()
    iy = 0.5 * base_model.hbar * pauli_y()
    iz = 0.5 * base_model.hbar * pauli_z()
    initial_state = np.array([1.0 + 0.0j], dtype=np.complex128)

    for local_index, spin_index in enumerate(spin_indices):
        h_cluster = h_cluster + _embed_operator(base_model.h_bath[spin_index], local_index, n_sites)
        for axis in range(3):
            coupling_ops[axis] = coupling_ops[axis] + _embed_operator(base_model.bath_ops[spin_index][axis], local_index, n_sites)
        embedded_spin_ops[spin_index] = (
            _embed_operator(ix, local_index, n_sites),
            _embed_operator(iy, local_index, n_sites),
            _embed_operator(iz, local_index, n_sites),
        )
        initial_state = np.kron(initial_state, base_model.chi0_list[spin_index])

    for left_offset, left_spin in enumerate(spin_indices):
        for right_spin in spin_indices[left_offset + 1:]:
            coupling = bath_pair_couplings[left_spin, right_spin]
            left_ops = embedded_spin_ops[left_spin]
            right_ops = embedded_spin_ops[right_spin]
            h_cluster = h_cluster + coupling * (left_ops[2] @ right_ops[2])
            h_cluster = h_cluster - 0.5 * coupling * (left_ops[0] @ right_ops[0] + left_ops[1] @ right_ops[1])

    return BathCluster(
        cluster_id=cluster_id,
        spin_indices=spin_indices,
        hamiltonian=h_cluster,
        coupling_ops=(coupling_ops[0], coupling_ops[1], coupling_ops[2]),
        initial_state=initial_state,
        embedded_spin_ops=embedded_spin_ops,
    )


def build_interacting_bath_model(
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
    nv_state: str = "ramsey-0-1",
    lambda_bb: float = 1.0,
    cluster_max_size: int = 1,
    sequence: str = "ramsey",
    pulse_params: dict[str, Any] | None = None,
    nv_bath_coupling_scale: float = 1.0,
    secular_approximation: bool = True,
    bath_config: "BathConfiguration | None" = None,
) -> InteractingBathModel:
    """Build an interacting-bath model with deterministic bath clusters."""
    base_model = build_nv_bath_model(
        n_bath,
        r_min,
        r_max,
        B_z=B_z,
        seed=seed,
        hbar=hbar,
        dt=dt,
        t_max=t_max,
        freq_unit_hz=freq_unit_hz,
        nv_state=nv_state,
        bath_config=bath_config,
    )
    pulse_params = pulse_params or {}
    pulse_sequence = build_pulse_sequence(
        sequence,
        t_max=t_max,
        dt=dt,
        system_pulse=pulse_params.get("system_pulse"),
    )
    bath_pair_couplings = compute_secular_bath_couplings(
        base_model.bath_config.positions,
        lambda_bb=lambda_bb,
        freq_unit_hz=freq_unit_hz,
    )
    full_dipolar_strengths = None
    full_dipolar_dir_tensors = None
    if not secular_approximation:
        full_dipolar_strengths, full_dipolar_dir_tensors = compute_full_dipolar_bath_couplings(
            base_model.bath_config.positions,
            lambda_bb=lambda_bb,
            freq_unit_hz=freq_unit_hz,
        )
    partition = build_cluster_partition(bath_pair_couplings, cluster_max_size=cluster_max_size)
    clusters = tuple(
        _build_cluster(cluster_id, spin_indices, base_model, bath_pair_couplings)
        for cluster_id, spin_indices in enumerate(partition.clusters)
    )

    local_hamiltonians = [base_model.h_nv]
    initial_states = [base_model.psi0.copy()]
    factor_labels = ["system"]
    for cluster in clusters:
        local_hamiltonians.append(cluster.hamiltonian)
        initial_states.append(cluster.initial_state.copy())
        factor_labels.append(f"cluster-{cluster.cluster_id}")

    channels: list[InteractingChannel] = []
    for cluster in clusters:
        factor_index = 1 + cluster.cluster_id
        for axis, system_op in enumerate(base_model.system_ops):
            channels.append(
                InteractingChannel(
                    left_factor=0,
                    right_factor=factor_index,
                    left_op=system_op,
                    right_op=nv_bath_coupling_scale * cluster.coupling_ops[axis],
                    label=f"system-cluster:{cluster.cluster_id}:axis-{axis}",
                )
            )

    for left_spin in range(n_bath):
        left_cluster = partition.cluster_of_spin[left_spin]
        for right_spin in range(left_spin + 1, n_bath):
            right_cluster = partition.cluster_of_spin[right_spin]
            if left_cluster == right_cluster:
                continue
            coupling = bath_pair_couplings[left_spin, right_spin]
            if abs(coupling) < 1e-30:
                continue
            left_ops = clusters[left_cluster].embedded_spin_ops[left_spin]
            right_ops = clusters[right_cluster].embedded_spin_ops[right_spin]
            coefficients = (-0.5 * coupling, -0.5 * coupling, coupling)
            axis_labels = ("x", "y", "z")
            for axis, coefficient in enumerate(coefficients):
                channels.append(
                    InteractingChannel(
                        left_factor=1 + left_cluster,
                        right_factor=1 + right_cluster,
                        left_op=left_ops[axis],
                        right_op=coefficient * right_ops[axis],
                        label=f"bathbath:{left_spin}-{right_spin}:{axis_labels[axis]}",
                    )
                )

    return InteractingBathModel(
        base_model=base_model,
        lambda_bb=lambda_bb,
        cluster_max_size=cluster_max_size,
        pulse_sequence=pulse_sequence,
        bath_pair_couplings=bath_pair_couplings,
        partition=partition,
        clusters=clusters,
        local_hamiltonians=tuple(local_hamiltonians),
        initial_states=tuple(initial_states),
        channels=tuple(channels),
        factor_labels=tuple(factor_labels),
        nv_bath_coupling_scale=nv_bath_coupling_scale,
        secular_approximation=secular_approximation,
        full_dipolar_strengths=full_dipolar_strengths,
        full_dipolar_dir_tensors=full_dipolar_dir_tensors,
    )

