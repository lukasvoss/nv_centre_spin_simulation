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
    # PyCCE 1.1.1 is incompatible with numpy >= 2.0 (np.unicode_ removed)
    # and scipy >= 1.14 (scipy.sparse.sputils.isintlike removed).
    # Apply compatibility shims before importing.
    import sys

    # scipy shim
    try:
        from scipy.sparse import sputils as _sputils
        if not hasattr(_sputils, 'isintlike'):
            _sputils.isintlike = lambda x: isinstance(x, (int, np.integer))
    except ImportError:
        pass

    # numpy shim
    if not hasattr(np, 'unicode_'):
        np.unicode_ = np.str_
    if not hasattr(np, 'string_'):
        np.string_ = np.bytes_
    if not hasattr(np, 'float_'):
        np.float_ = np.float64
    if not hasattr(np, 'complex_'):
        np.complex_ = np.complex128
    if not hasattr(np, 'int_'):
        np.int_ = np.intp
    if not hasattr(np, 'bool_'):
        np.bool_ = np.bool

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

    # Create BathArray with point-dipole hyperfine tensors
    bath_array = pycce.BathArray(n_bath)
    bath_array['N'] = ['13C'] * n_bath
    bath_array['xyz'] = positions
    bath_array.from_point_dipole([0., 0., 0.])

    # Map sequence name to number of pi-pulses
    if sequence == "ramsey":
        pulses = 0
    elif sequence == "hahn":
        pulses = 1
    elif sequence.startswith("cpmg-"):
        pulses = int(sequence.split("-")[1])
    else:
        pulses = 0

    # r_dipole: include all bath-bath pairs within this radius (Angstrom)
    max_dist = float(np.max(np.linalg.norm(positions, axis=1))) * 3
    r_dipole = max(max_dist, 50.0)

    # Set up Simulator (NV center: S=1)
    sim = pycce.Simulator(
        spin=1,
        bath=bath_array,
        magnetic_field=[0, 0, B_z],
        order=order,
        r_dipole=r_dipole,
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
