# Agent Notes

This repository is a research archive, not yet a Python project. Agents should optimize for reconstruction and clarification, not for adding speculative features.

## What This Repo Is

- A bachelor-thesis-era codebase centered on Breuer's exact quantum jump approach.
- Mostly MATLAB scripts plus reference PDFs.
- Focused first on benchmark spin models, then on mean-field extensions, and only partly on NV-centre-specific physics.

## What Is Actually Checked In

- Core MATLAB benchmarks for two coupled spin-1/2 systems in `matlab_code/good_versions/`.
- Experimental higher-spin and NV-related scripts in `matlab_code/experimental_versions/`.
- Thesis and literature PDFs.

## Important Reality Check

Do not assume the full NV-centre plus surrounding `13C` bath model already exists in code form here.

The clearest NV-related MATLAB file currently present is:

- `matlab_code/experimental_versions/Diamond_Hamiltonian.m`

That script models the NV electronic spin coupled to the nitrogen nuclear spin (`14N` or `15N`) and performs exact propagation. It is not the full bath simulation described in the thesis abstract.

## Best Entry Points

Read these first when starting technical work:

1. `README.md`
2. `docs/repo-guide.md`
3. `docs/python-porting-plan.md`
4. `bachelor_thesis_voss.pdf`
5. `matlab_code/good_versions/Test_UnitaryProp_H_I.m`
6. `matlab_code/good_versions/Test_Jumps_H_I.m`
7. `matlab_code/good_versions/Simulation_Meanfield.m`

## Working Assumptions

- Treat `matlab_code/good_versions/` as the main behavioral reference.
- Treat `matlab_code/experimental_versions/` as exploratory unless confirmed otherwise.
- Preserve the thesis notation where practical:
  `psi`, `chi`, `Phi`, `H_I`, `A`, `B`, `gamma`, `meanA`, `meanB`, `deltaA`, `deltaB`.
- Separate physics, solvers, observables, and plotting when creating Python code.

## Preferred Migration Strategy

- First recover the exact two-spin benchmark.
- Then recover the stochastic jump benchmark.
- Then recover the mean-field variant.
- Only then move to higher-spin and NV-centre Hamiltonians.
- Reconstruct the `13C` bath model from the thesis text if needed; do not invent missing physics.

## Good Practices For Future Changes

- Keep new code modular and testable.
- Add deterministic tests for exact propagation before adding Monte Carlo experiments.
- Use explicit RNG seeds for stochastic simulations.
- Avoid copying MATLAB script structure directly into Python.
- Document any inferred physics assumptions in Markdown next to the code.

## If You Need Scientific Context

Use these local sources first:

- `bachelor_thesis_voss.pdf`
- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`

If something is unclear, prefer stating the uncertainty explicitly over silently guessing the intended model.
