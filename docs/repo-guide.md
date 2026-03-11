# Repository Guide

This document explains what is actually present in the repository and how the MATLAB files fit together.

## High-Level Reading Of The Repo

The repository has three layers:

1. theory and project intent in `bachelor_thesis_voss.pdf`,
2. background literature in `literature/`,
3. MATLAB prototypes in `matlab_code/`.

The MATLAB code is not organized as a package. It is a collection of standalone scripts used for experiments, benchmarking, and figure generation.

## Directory Map

### `matlab_code/good_versions/`

These are the best starting points for understanding the implemented numerics.

- `Test_UnitaryProp_H_I.m`
  Small exact benchmark for two coupled spin-1/2 systems. Propagates the full four-dimensional state unitarily and prints the trace and interaction-energy expectation value.

- `Test_Jumps_H_I.m`
  Minimal Breuer jump benchmark for the same two-spin system. Useful as the first stochastic reference implementation.

- `Fourdimensional_Hamiltonian.m`
  Exact four-dimensional Hamiltonian propagation for the benchmark model.

- `Fourdimensional_Hamiltonian_Meanfield.m`
  Experimental mean-field Hamiltonian form for the same benchmark setting.

- `Simulation_normal.m`
  Main direct jump simulation for two coupled spin-1/2 states. Tracks jump events, waiting times, trajectory propagation, sample averages, and observables such as `<S_x \otimes S_x>`.

- `Simulation_Meanfield.m`
  Mean-field-corrected jump simulation for the same benchmark system. Good reference for the `meanA`, `meanB`, `deltaA`, `deltaB` split.

- `Combined_expval_H_I.m`
  Side-by-side comparison of exact unitary propagation, the normal jump method, and the mean-field jump method via the interaction Hamiltonian expectation value.

- `Inverse_Method_without_gamma.m`
  Toy inverse-transform sampling experiment for Poisson-distributed counts.

- `Geiger_Counter_Lambda_without_gamma.m`
  Toy exponential waiting-time simulation. This is conceptually related to jump-time sampling rather than the spin dynamics directly.

- `Simulation Figures/`
  Saved figures produced by the benchmark scripts.

### `matlab_code/experimental_versions/`

These files are exploratory and should be treated as prototypes rather than clean references.

- `VariableDimensions.m`
  Exact propagation generalized to arbitrary spin `s` with Hilbert-space dimension `d = 2s + 1`.

- `VariableDimensions_Meanfield.m`
  Mean-field jump simulation generalized to higher spins.

- `VariableDimensions_UnitaryProp.m`
  Exact unitary propagation for the higher-spin generalized model.

- `Highdimensional_Spins.m`
  Older larger-spin experiment using explicit matrix constructions.

- `Diamond_Hamiltonian.m`
  The only clearly NV-related checked-in script. It builds an NV electronic-spin Hamiltonian coupled to the nitrogen nuclear spin (`14N` or `15N`) and propagates it unitarily.

- `Integral_Inverse_Method*.m`, `WaitingTime_*.m`, `Geiger_Counter*.m`
  Waiting-time and inverse-method experiments around stochastic jump timing.

- `difference_norm_jump_meanfield.m`, `Meanfield_Expval_H_I.m`, `Expval_H_I*.m`
  Comparison and diagnostic experiments for observables and convergence.

### `literature/`

This folder contains the papers that define the scientific context. The two most relevant anchors for future code work are:

- `Breuer 2004 - Exact quantum jump approch.pdf`
- `The nitrogen-vacancy colour centre in diamond.pdf`

## What The Current MATLAB Code Actually Implements

### Clearly implemented

- Two coupled spin-1/2 benchmark systems.
- Exact unitary propagation of the combined state.
- Stochastic jump propagation for product states.
- Mean-field-shifted jump propagation.
- Some generalization to larger spin values.
- Diagnostic plots for convergence, norms, waiting times, and interaction-energy expectation values.

### Partially implemented or exploratory

- Higher-spin generalization beyond the smallest benchmark.
- Waiting-time formulations separate from direct Bernoulli jump stepping.
- Mean-field variants with several alternative formulations.

### Not clearly present as runnable code

- A full Python implementation.
- A clean, packaged software architecture.
- Automated validation or regression tests.
- A clearly recoverable implementation of the full NV-centre plus surrounding `13C` bath model described in the thesis.

## Core Mathematical Pattern In The MATLAB Scripts

Across the benchmark scripts, the same structure appears repeatedly:

1. define local spin operators such as `S_x`, `S_z`, `A`, and `B`,
2. choose initial product states `psi` and `chi`,
3. propagate either:
   - the full joint state `Phi = kron(psi, chi)` exactly, or
   - the factorized states `psi` and `chi` using a stochastic jump rule,
4. repeat many trajectories,
5. average trajectories to estimate expectation values and check convergence.

For the normal jump method, a typical step is:

- compute `gamma = ||A psi|| ||B chi|| / (||psi|| ||chi||)`,
- set jump probability `prob = gamma * dt`,
- with probability `prob`, apply jump operators,
- otherwise apply deterministic drift / propagation.

For the mean-field variant, the scripts introduce:

- `meanA = <psi|A|psi> / <psi|psi>`,
- `meanB = <chi|B|chi> / <chi|chi>`,
- `deltaA = A - meanA I`,
- `deltaB = B - meanB I`,

and use `deltaA`, `deltaB` in the jump rate and jump operators while adding mean-field drift terms in the no-jump propagation.

## Practical Caveats For Future Work

- Many scripts are one-off experiments and contain commented plotting code, duplicated logic, and inconsistent naming.
- Several files mix physics logic, trajectory simulation, averaging, and plotting in a single script.
- Some scripts are clean benchmarks; others are rough notebooks in script form.
- The repo should be read as "research numerics plus notes", not as production-quality scientific software.

## Best Source Files For A Python Rewrite

If the goal is a faithful Python port, use these in order:

1. `matlab_code/good_versions/Test_UnitaryProp_H_I.m`
2. `matlab_code/good_versions/Test_Jumps_H_I.m`
3. `matlab_code/good_versions/Simulation_Meanfield.m`
4. `matlab_code/good_versions/Combined_expval_H_I.m`
5. `matlab_code/experimental_versions/VariableDimensions*.m`
6. `matlab_code/experimental_versions/Diamond_Hamiltonian.m`

That order moves from smallest exact benchmark to stochastic benchmark, then to mean-field, then to higher-spin and NV-specific physics.
