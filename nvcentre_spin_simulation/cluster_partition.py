"""Deterministic bath-cluster construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClusterPartition:
    clusters: tuple[tuple[int, ...], ...]
    edge_weights: np.ndarray
    cluster_of_spin: tuple[int, ...]


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.cluster_size = [1] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union_if_allowed(self, left: int, right: int, max_size: int) -> bool:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return False
        merged_size = self.cluster_size[root_left] + self.cluster_size[root_right]
        if merged_size > max_size:
            return False
        if self.cluster_size[root_left] < self.cluster_size[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        self.cluster_size[root_left] = merged_size
        return True


def build_cluster_partition(edge_weights: np.ndarray, cluster_max_size: int) -> ClusterPartition:
    """Greedily merge the strongest bath-bath edges subject to a cluster-size cap."""
    if edge_weights.ndim != 2 or edge_weights.shape[0] != edge_weights.shape[1]:
        raise ValueError("edge_weights must be a square matrix.")
    n_bath = edge_weights.shape[0]
    if cluster_max_size < 1:
        raise ValueError("cluster_max_size must be at least 1.")

    union_find = _UnionFind(n_bath)
    edges: list[tuple[float, int, int]] = []
    for left in range(n_bath):
        for right in range(left + 1, n_bath):
            weight = float(abs(edge_weights[left, right]))
            edges.append((-weight, left, right))
    edges.sort()

    for _, left, right in edges:
        union_find.union_if_allowed(left, right, cluster_max_size)

    grouped: dict[int, list[int]] = {}
    for spin in range(n_bath):
        root = union_find.find(spin)
        grouped.setdefault(root, []).append(spin)

    clusters = tuple(tuple(sorted(spins)) for _, spins in sorted((min(spins), spins) for spins in grouped.values()))
    cluster_of_spin = [0] * n_bath
    for cluster_index, spins in enumerate(clusters):
        for spin in spins:
            cluster_of_spin[spin] = cluster_index

    return ClusterPartition(
        clusters=clusters,
        edge_weights=np.array(edge_weights, dtype=float, copy=True),
        cluster_of_spin=tuple(cluster_of_spin),
    )

