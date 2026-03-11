# NV-Centre Spin Simulation

Stochastic simulation of open quantum spin systems, motivated by the nitrogen-vacancy (NV) centre in diamond and its interaction with surrounding nuclear spins (e.g. <sup>13</sup>C). Originally developed as part of a bachelor thesis.

## Overview

This project implements and benchmarks several approaches to simulating the dynamics of coupled spin systems in an open quantum systems framework:

- **Exact unitary propagation** of full joint states for small benchmark systems
- **Breuer's exact quantum jump method** for product-state stochastic trajectories ([Breuer 2004](literature/))
- **Mean-field-corrected jump method** that introduces expectation-value-based drift corrections
- **Higher-spin generalization** beyond the minimal spin-1/2 benchmark
- **NV-centre Hamiltonian** construction for the electronic spin coupled to nitrogen nuclear spins (<sup>14</sup>N / <sup>15</sup>N)

The codebase contains both the original MATLAB prototypes used during the thesis and a clean Python reimplementation with automated verification.

## Repository Structure

```
bachelor_thesis_voss.pdf          # Full thesis (scientific reference)
literature/                       # Background papers (Breuer 2004, NV-centre reviews, etc.)

matlab_code/
  good_versions/                  # Clean MATLAB benchmarks and figures
  experimental_versions/          # Exploratory scripts (higher spins, NV Hamiltonian)

nvcentre_spin_simulation/         # Python simulation package
  operators.py                    #   Spin operator builders (Pauli, generic spin-s)
  models.py                       #   Hamiltonian builders (two-spin, higher-spin, NV)
  solvers.py                      #   Exact, jump, and mean-field propagators
  observables.py                  #   Expectation values and diagnostics
  experiments.py                  #   Convergence studies and batch runners
  run_benchmarks.py               #   CLI entry point

verification/                     # Independent verification harness
  engines.py                      #   Propagation engines (faithful MATLAB + corrected)
  scenarios.py                    #   Test scenarios matching MATLAB scripts
  suites.py                       #   Convergence suite runners
  run.py                          #   CLI for full verification

tests/
  test_implementation.py          # Tests for the Python simulation package
  test_verification.py            # Tests for the verification harness

docs/
  repo-guide.md                   # Detailed map of MATLAB files
  python-porting-plan.md          # Migration strategy and phasing
  verification-findings.md        # Results of verifying MATLAB code
  what-has-been-done-and-next-steps.md
  *.json / *.png                  # Benchmark results and convergence plots
```

## Quick Start

**Requirements:** Python 3.10+, NumPy, SciPy, Matplotlib

```bash
# Run all tests
python3 -m unittest discover -s tests -v

# Run the two-spin benchmark (exact + jump + mean-field comparison)
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark two-spin --solver compare

# Run the higher-spin benchmark
python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark higher-spin --solver compare

# Run the full verification suite against MATLAB behavior
python3 -m verification.run --suite all --mode both --json-out docs/verification-results.json
```

## Key Findings

The Python verification harness confirmed that the archived MATLAB code is **partly correct but not uniformly trustworthy**:

- The exact deterministic benchmarks preserve norm as expected
- The plain two-spin jump benchmark supports convergence of sample means toward the exact state
- The higher-spin (s = 5/2) benchmarks are numerically healthy
- The mean-field implementation needs further scrutiny -- norm behavior is fine but state-error convergence is weak in the two-spin case
- Several MATLAB scripts contain an off-by-one propagation bug and inconsistent initial conditions

See [docs/verification-findings.md](docs/verification-findings.md) for the full analysis.

## Scientific Background

The core numerical method is Breuer's exact quantum jump approach for open systems in spin baths. For a system of two coupled spins with interaction Hamiltonian H_I = A &otimes; B, a single stochastic trajectory evolves product states |&psi;&rangle; &otimes; |&chi;&rangle; via:

1. Compute jump rate &gamma; = ||A&psi;|| &middot; ||B&chi;|| / (||&psi;|| &middot; ||&chi;||)
2. With probability &gamma;&middot;dt, apply jump operators; otherwise apply deterministic drift
3. Average over many trajectories to recover the exact density matrix evolution

The mean-field variant replaces A, B with fluctuation operators &delta;A = A - &langle;A&rangle;, &delta;B = B - &langle;B&rangle; and adds compensating drift terms.

## Next Steps

The recommended path forward (see [docs/what-has-been-done-and-next-steps.md](docs/what-has-been-done-and-next-steps.md)):

1. Add deterministic NV Hamiltonian support to the Python package
2. Build a clean Python version of the `Diamond_Hamiltonian.m` benchmark
3. Add tests for NV-specific Hermiticity, eigenvalues, and norm preservation
4. Only then extend to surrounding <sup>13</sup>C bath spins and stochastic sampling

## License

This repository is a research archive. No license has been specified yet.
