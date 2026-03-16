# CLAUDE.md

## Project Overview

This is a quantum physics simulation project for NV-centre spin dynamics. It contains MATLAB prototypes from a bachelor thesis and a clean Python reimplementation with verification infrastructure.
The vision for this project is written into plan/vision.md

## Key Commands

```bash
# Run all tests
python3 -m unittest discover -s tests -v

# Run benchmarks
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark two-spin --solver compare
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark higher-spin --solver compare

# Run NV-nitrogen benchmark
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-nitrogen

# Run NV + 13C bath simulation
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-bath --n-bath 10 --r-min 5 --r-max 30 --solver jump

# Run verification suite
python3 -m verification.run --suite all --mode both --json-out docs/verification-results.json
```

## Architecture

- `nvcentre_spin_simulation/` -- Main Python simulation package
  - `operators.py` -- Spin operator builders (Pauli matrices, generic spin-s, including S_y)
  - `models.py` -- Hamiltonian builders for benchmark models
  - `solvers.py` -- Propagation engines: exact unitary, Breuer jump, mean-field jump
  - `observables.py` -- Expectation value computation
  - `experiments.py` -- Batch trajectory runners and convergence studies
  - `constants.py` -- Physical constants (mu_0, gamma_e, gamma_13C, etc.)
  - `nv_model.py` -- NV-centre + nitrogen Hamiltonian (14N, 15N) and exact propagation
  - `bath_geometry.py` -- Random 13C bath positions and dipolar coupling tensors
  - `nv_bath_model.py` -- NV + 13C bath model builder (product-state ansatz)
  - `bath_solvers.py` -- Stochastic jump and mean-field solvers for multi-bath system
  - `bath_observables.py` -- NV spin expectations, coherence signal, coupling analysis
  - `bath_experiments.py` -- Bath experiment runners (decoherence, convergence, coupling)
  - `run_benchmarks.py` -- CLI entry point (now supports nv-nitrogen and nv-bath)
- `verification/` -- Independent harness that checks Python results against MATLAB behavior
  - Has both "faithful MATLAB" mode (reproducing bugs) and "corrected reference" mode
- `tests/` -- Unit tests for both packages (unittest-based)
- `matlab_code/good_versions/` -- Clean MATLAB benchmark scripts (source of truth for porting)
- `matlab_code/experimental_versions/` -- Exploratory MATLAB scripts (treat with caution)
- `docs/` -- Documentation, benchmark results (JSON), and convergence plots (PNG)

## Physics Context

- Breuer's exact quantum jump approach for open quantum systems in spin baths
- Two coupled spins with interaction H_I = A tensor B
- Jump rate: gamma = ||A*psi|| * ||B*chi|| / (||psi|| * ||chi||)
- Mean-field variant uses deltaA = A - <A>, deltaB = B - <B>
- NV-centre = nitrogen-vacancy defect in diamond; couples to surrounding 13C nuclear spins

## Notation Conventions

Preserve thesis notation: `psi`, `chi`, `Phi`, `H_I`, `A`, `B`, `gamma`, `meanA`, `meanB`, `deltaA`, `deltaB`.

## Known Issues in MATLAB Code

- Off-by-one in time loop (endpoint-inclusive `0:dt:t_max` with `numel` steps)
- Reversed Kronecker ordering in `Simulation_Meanfield.m`
- Inconsistent initial states across scripts being compared
- Mean-field two-spin convergence is weak (not a reliable reference)

## Development Guidelines

- NumPy/SciPy stack only; no heavy frameworks
- Use explicit RNG seeds for reproducible stochastic trajectories
- Keep physics, solvers, observables, and plotting cleanly separated
- Add deterministic tests before Monte Carlo tests
- Do not trust MATLAB mean-field code as ground truth without re-derivation
- Port in order: exact benchmark -> jump benchmark -> mean-field -> higher spin -> NV Hamiltonian -> 13C bath
