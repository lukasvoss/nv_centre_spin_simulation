from __future__ import annotations

import math

import numpy as np


def pauli_x() -> np.ndarray:
    return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)


def pauli_y() -> np.ndarray:
    return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)


def pauli_z() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def basis_state(dim: int, index: int) -> np.ndarray:
    state = np.zeros(dim, dtype=np.complex128)
    state[index] = 1.0
    return state


def spin_matrices(s: float, hbar: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct spin matrices with the same indexing convention as the MATLAB code."""
    dim = int(round(2 * s + 1))
    sx = np.zeros((dim, dim), dtype=np.complex128)
    sy = np.zeros((dim, dim), dtype=np.complex128)
    sz = np.zeros((dim, dim), dtype=np.complex128)

    for a in range(1, dim + 1):
        for b in range(1, dim + 1):
            prefactor = (s + 1) * (a + b - 1) - a * b
            magnitude = math.sqrt(max(0.0, prefactor))

            if a == b + 1:
                sx[a - 1, b - 1] = hbar / 2 * magnitude
                sy[a - 1, b - 1] = 1.0j * hbar / 2 * magnitude
            elif a + 1 == b:
                sx[a - 1, b - 1] = hbar / 2 * magnitude
                sy[a - 1, b - 1] = -1.0j * hbar / 2 * magnitude

            if a == b:
                sz[a - 1, b - 1] = hbar * (s + 1 - b)

    return sx, sy, sz
