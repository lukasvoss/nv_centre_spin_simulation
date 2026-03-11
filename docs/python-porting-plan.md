# Python Porting Plan

This document proposes a sensible way to rebuild the project in Python without losing the scientific intent of the MATLAB work.

## Goal

Recreate the thesis numerics in Python in a way that is:

- faithful to the benchmark MATLAB behavior,
- modular enough to support extensions,
- testable,
- readable by humans and coding agents.

The right strategy is to port the smallest benchmark first and only then move toward realistic NV-centre models.

## Recommended Principles

- Keep physics definitions separate from simulation algorithms.
- Separate trajectory generation from plotting.
- Make random-number generation explicit through a seeded RNG.
- Prefer small pure functions over notebook-style monolithic scripts.
- Treat the MATLAB outputs as reference behavior, not as code structure to copy literally.

## Suggested Python Layout

When code is eventually added, a structure like this is a good fit:

```text
src/nvcentre_spin_simulation/
  operators.py
  states.py
  observables.py
  models/
    two_spin_benchmark.py
    higher_spin_benchmark.py
    nv_centre.py
  solvers/
    unitary.py
    breuer_jump.py
    mean_field_jump.py
  experiments/
    benchmark_two_spin.py
    compare_hi_expectation.py
    higher_spin_scan.py
    nv_centre_scan.py
tests/
docs/
```

## Porting Order

### Phase 1: Exact two-spin benchmark

Rebuild the deterministic reference first.

Targets:

- `matlab_code/good_versions/Test_UnitaryProp_H_I.m`
- `matlab_code/good_versions/Fourdimensional_Hamiltonian.m`

Python scope:

- Pauli matrices,
- Kronecker products,
- exact Hamiltonian assembly,
- matrix exponential time propagation,
- trace and `<H_I>` checks.

Success criteria:

- norm stays at 1 within numerical tolerance,
- expectation values match MATLAB qualitatively and, ideally, numerically.

### Phase 2: Breuer jump benchmark

Next, port the minimal stochastic jump method.

Target:

- `matlab_code/good_versions/Test_Jumps_H_I.m`

Python scope:

- trajectory stepping with `dt`,
- jump probability from `gamma`,
- repeated Monte Carlo trajectories,
- empirical estimate of trace and `<H_I>`.

Success criteria:

- sample averages converge toward the exact benchmark as trajectory count increases.

### Phase 3: Mean-field jump method

Then port the mean-field correction.

Targets:

- `matlab_code/good_versions/Simulation_Meanfield.m`
- `matlab_code/good_versions/Combined_expval_H_I.m`

Python scope:

- computation of `meanA`, `meanB`, `deltaA`, `deltaB`,
- modified drift terms,
- comparison against the normal jump method and exact propagation.

Success criteria:

- reproduce the same qualitative convergence and interaction-energy behavior as in MATLAB figures.

### Phase 4: Higher-spin generalization

Only after the spin-1/2 benchmark is solid, generalize the operator construction.

Targets:

- `matlab_code/experimental_versions/VariableDimensions.m`
- `matlab_code/experimental_versions/VariableDimensions_Meanfield.m`
- `matlab_code/experimental_versions/VariableDimensions_UnitaryProp.m`

Python scope:

- generic spin-`s` operator builders,
- reusable Hilbert-space dimension handling,
- computational scaling checks.

### Phase 5: NV-centre Hamiltonian

Port the NV-specific Hamiltonian only after the benchmarks are stable.

Target:

- `matlab_code/experimental_versions/Diamond_Hamiltonian.m`

Python scope:

- spin-1 electronic operators,
- nitrogen nuclear-spin operators for `14N` and `15N`,
- zero-field splitting and hyperfine terms,
- exact propagation and spectral diagnostics.

Important note:

This script models the NV electronic spin plus the nitrogen nucleus. It is not yet the full surrounding-`13C` bath model described in the thesis abstract.

### Phase 6: Reconstruct the `13C` bath model

This phase likely requires going back to the thesis text, not just the MATLAB files.

Inputs:

- `bachelor_thesis_voss.pdf`,
- `literature/Breuer 2004 - Exact quantum jump approch.pdf`,
- NV-centre background papers in `literature/`.

Likely work:

- define the bath-spin geometry and couplings,
- decide which assumptions from the thesis remain valid,
- rebuild the pairwise / independent interaction model explicitly,
- verify weak-coupling results first.

## Recommended Numerical Stack

Start simple:

- `numpy` for arrays and linear algebra,
- `scipy.linalg.expm` for matrix exponentials,
- `numpy.random.Generator` for reproducible trajectories,
- `pytest` for benchmarks and invariants,
- `matplotlib` only after the numerical core is stable.

Avoid introducing heavier tools until the baseline implementation is correct.

## Minimum Test Plan

The first Python version should have tests for:

- Pauli and spin-`s` operator construction,
- Hamiltonian shapes and Hermiticity,
- norm preservation for exact propagation,
- convergence of Monte Carlo estimates toward exact benchmarks,
- consistency of mean-field quantities such as `deltaA = A - meanA I`.

## Suggested First Deliverable

The most useful first milestone is not "simulate the full NV-centre bath". It is:

"Build a clean Python benchmark package that reproduces the two-spin exact, jump, and mean-field results from the MATLAB `good_versions` scripts."

Once that exists, the NV-centre work becomes an extension rather than a restart.
