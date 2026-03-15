"""Adapter for running PyCCE gCCE calculations on our bath configurations."""

from __future__ import annotations

import numpy as np


def bath_config_to_pycce_atoms(bath_config, freq_unit_hz: float = 1e5) -> np.ndarray:
    """Convert a BathConfiguration to a PyCCE-compatible atom array.

    Returns an Nx4 array: columns are (x, y, z, species_id).
    Positions are in Angstrom.
    """
    positions = bath_config.positions  # already in Angstrom
    n_bath = positions.shape[0]
    atoms = np.zeros((n_bath, 4), dtype=float)
    atoms[:, :3] = positions
    atoms[:, 3] = 1.0  # species_id for 13C
    return atoms


def run_pycce_coherence(
    bath_config,
    B_z: float,
    order: int,
    sequence: str,
    t_max: float,
    n_points: int,
    freq_unit_hz: float = 1e5,
) -> dict:
    """Run a PyCCE gCCE calculation and return coherence vs time.

    Parameters
    ----------
    bath_config : BathConfiguration
        Bath geometry from our model.
    B_z : float
        External magnetic field in Tesla.
    order : int
        CCE order (e.g., 2, 3, 4).
    sequence : str
        Pulse sequence name (ramsey, hahn, cpmg-N).
    t_max : float
        Maximum time in simulation units.
    n_points : int
        Number of time points.
    freq_unit_hz : float
        Frequency unit for conversion.

    Returns
    -------
    dict
        {"times": array, "coherence": array}
    """
    try:
        import pycce
    except ImportError:
        raise ImportError(
            "PyCCE is required for this benchmark. Install with: pip install pycce"
        )

    # Convert time from simulation units to seconds
    t_max_seconds = t_max / freq_unit_hz
    time_space = np.linspace(0, t_max_seconds, n_points)

    # Set up the bath
    positions = bath_config.positions  # Angstrom
    n_bath = positions.shape[0]

    # Create BathArray
    bath_array = pycce.BathArray(n_bath)
    bath_array['xyz'] = positions
    bath_array['N'] = ['13C'] * n_bath

    # Map sequence name
    if sequence == "ramsey":
        pulses = 0
    elif sequence == "hahn":
        pulses = 1
    elif sequence.startswith("cpmg-"):
        pulses = int(sequence.split("-")[1])
    else:
        pulses = 0

    # Set up Simulator
    # NV center: S=1, zero-field splitting D=2.87 GHz
    sim = pycce.Simulator(
        spin=1,
        bath=bath_array,
        magnetic_field=[0, 0, B_z],
        order=order,
    )

    # Run CCE calculation
    result = sim.compute(
        time_space,
        method='CCE',
        pulses=pulses,
    )

    coherence = np.abs(result)
    # Convert times back to simulation units
    times_sim = time_space * freq_unit_hz

    return {
        "times": times_sim.tolist(),
        "coherence": coherence.tolist(),
    }
