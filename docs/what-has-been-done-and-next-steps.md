# What Has Been Done And Next Steps

This document summarizes the current state of the repository after the Python verification and first implementation passes, and defines the recommended next implementation steps.

## What Has Been Done

### Repository documentation

- Added a project overview in `README.md`.
- Added a repository map in `docs/repo-guide.md`.
- Added a Python migration roadmap in `docs/python-porting-plan.md`.
- Added repo-specific agent guidance in `AGENTS.md`.

### Python verification harness

A Python-only verification package was added under `verification/` to check the archived MATLAB simulations systematically.

Implemented components:

- spin operator builders for spin-1/2 and generic spin-`s`,
- exact Hamiltonian builders for the two-spin and higher-spin benchmarks,
- NV Hamiltonian builder for `14N` and `15N`,
- exact propagation engine,
- normal jump engine,
- mean-field jump engine,
- faithful MATLAB-style mode,
- corrected reference mode,
- CLI runner via `python3 -m verification.run`.

### Automated checks

Added unit tests in `tests/test_verification.py` covering:

- Hermiticity of operators and Hamiltonians,
- exact norm preservation,
- product-state norm identities,
- MATLAB off-by-one step counting,
- mean-field Kronecker-order mismatch,
- consistency between single-trajectory and batch execution paths.

### Verification outputs

Generated:

- `docs/verification-results.json`
  Full machine-readable results from the verification harness.
- `docs/verification-findings.md`
  Human-readable interpretation of the results.

### Clean Python implementation baseline

A reusable Python simulation package was added under `nvcentre_spin_simulation/`.

Implemented components:

- spin-1/2 and generic spin-`s` operator support,
- benchmark model builders for the two-spin and higher-spin reference cases,
- exact propagator,
- plain stochastic jump propagator,
- clean mean-field propagator,
- experiment helpers for repeated seeded convergence studies,
- CLI runner via `python3 -m nvcentre_spin_simulation.run_benchmarks`.

### Implementation tests and outputs

Added unit tests in `tests/test_implementation.py` covering:

- exact norm preservation,
- product-state norm identities for jump and mean-field trajectories,
- benchmark-level convergence classification checks,
- solver-comparison checks for two-spin and higher-spin cases.

Generated implementation outputs:

- `docs/two-spin-benchmark-results.json`
- `docs/two-spin-benchmark-convergence.png`
- `docs/higher-spin-benchmark-results.json`
- `docs/higher-spin-benchmark-convergence.png`
- `docs/two-spin-solver-comparison-results.json`
- `docs/two-spin-solver-comparison.png`
- `docs/higher-spin-solver-comparison-results.json`
- `docs/higher-spin-solver-comparison.png`

## Main Findings So Far

### Confirmed healthy parts

- The exact deterministic benchmarks preserve norm as expected.
- The plain two-spin jump benchmark supports convergence of the sample-mean product state toward norm `1`.
- The higher-spin `s = 5/2` jump and mean-field scripts both support convergence under the current benchmark setup.
- The NV Hamiltonian script is Hermitian and preserves norm under exact propagation.

### Confirmed issues in the archived MATLAB code

- Off-by-one propagation due to looping over `numel(0:dt:t_max)` steps.
- Reversed Kronecker ordering in `Simulation_Meanfield.m`.
- Inconsistent initial state / time horizon across the core scripts being compared.
- Duplicate use of both `||<Phi>||` and `tr(<Phi><Phi|)` even though they are algebraically dependent.
- One wrong observable denominator in `Simulation_normal.m`, although it is numerically inert in the archived setup.

### Important interpretation

- `Simulation_normal.m` is only reliable after correcting bookkeeping and normalizing the comparison setup.
- `Simulation_Meanfield.m` is still not a trustworthy reference implementation. Its norm stays near `1`, but its convergence toward the exact state is too weak in the tested setup.
- The clean Python mean-field implementation reproduces that same qualitative picture in the two-spin benchmark: norm convergence is acceptable, but state-error improvement remains too weak for a clean "supports convergence" verdict.
- In the higher-spin `s = 5/2` benchmark, both the clean jump and clean mean-field implementations support convergence under the current setup.

### NV-centre + nitrogen Hamiltonian (Phase 5)

Added deterministic NV-centre model in `nvcentre_spin_simulation/nv_model.py`:

- `NVNitrogenModel` dataclass with full Hamiltonian, initial states, and operator references
- `build_nv_nitrogen_model(isotope)` for 14N and 15N with optional external B_z field
- `propagate_nv_exact(model)` for exact unitary propagation
- Eigenvalues cross-checked against the verification harness
- Tests in `tests/test_nv_model.py`: Hermiticity, real eigenvalues, norm preservation, eigenvalue cross-check

### 13C nuclear spin bath simulation (Phase 6)

Implemented the full NV + 13C bath simulation using Breuer's product-state ansatz:

- `constants.py` — physical constants (mu_0, gamma_e, gamma_13C, dipolar prefactor)
- `bath_geometry.py` — random bath positions (uniform in volume), dipolar coupling tensors (traceless, symmetric, 1/r^3 scaling)
- `nv_bath_model.py` — NV (S=1) + N independent I=1/2 bath spins with precomputed coupling operators B_{j,alpha}
- `bath_solvers.py` — Breuer jump solver (3N channels) and mean-field jump solver with delta operators
- `bath_observables.py` — NV spin expectations, coherence signal, interaction energy, coupling analysis
- `bath_experiments.py` — decoherence, convergence, and coupling-vs-distance experiment runners
- CLI extended: `--benchmark nv-nitrogen` and `--benchmark nv-bath` with `--n-bath`, `--r-min`, `--r-max`, `--b-field` options

Tests in `tests/test_bath_geometry.py` and `tests/test_nv_bath.py`:

- Dipolar tensor symmetry, tracelessness, z-axis structure, 1/r^3 scaling
- Volume uniformity of bath positions
- Single-bath-spin exact comparison (critical 6-dim validation)
- Zero-coupling unitary evolution test
- Norm preservation across trajectories
- Jump channel rate consistency
- Mean-field vs jump consistency at zero coupling
- Weak-coupling regime verification

## Recommended Next Steps

### What should come next

- Larger N studies to characterize decoherence timescales vs bath size
- Spin echo and dynamical decoupling sequences
- Comparison with analytical T2 predictions for dilute baths
- Performance optimization for large N (vectorized rate computation)
- Full reconstruction of thesis figures with realistic diamond lattice geometry

### What should wait until later

- Any large-scale refactor for performance beyond what is needed for the current simulation
- Trusting the MATLAB mean-field code as a source of truth without re-deriving the equations

## Reproduction Commands

To rerun the current verification work:

```bash
python3 -m unittest discover -s tests -v
python3 -m verification.run --suite all --mode both --json-out docs/verification-results.json
```

To rerun the current clean implementation benchmarks:

```bash
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark two-spin --solver compare
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark higher-spin --solver compare
```
