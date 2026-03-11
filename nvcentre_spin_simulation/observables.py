from __future__ import annotations

import numpy as np


def density_trace(phi: np.ndarray) -> float:
    return float(np.trace(np.outer(phi, phi.conj())).real)


def interaction_expectation(phi: np.ndarray, h_i: np.ndarray) -> float:
    return float(np.real(phi.conj().T @ h_i @ phi))


def state_error(phi: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(phi - reference))
