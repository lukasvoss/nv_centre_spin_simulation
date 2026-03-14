# Nonequilibrium Novelty Refresh

## Purpose

This note freezes the claim boundary for the paper-first nonequilibrium phase.

The working claim for this phase is:

> In a localized dilute interacting `13C` regime, repeated NV reset produces measurable nonequilibrium bath response, clustered Breuer propagation captures it with exact-anchor support, and early-cycle observables predict later-cycle response.

This claim should be downgraded immediately if the widened paper dataset weakens any of the core gates. The fallback wording is:

> Localized interacting `13C` regime with promising but not broad robustness.

## Claim-by-claim comparison

### `literature/Breuer 2004 - Exact quantum jump approch.pdf`

- Breuer provides the stochastic product-state foundation.
- It does not provide an NV-specific repeated-reset `NV + 13C` cycle model.
- It does not address microscopic disorder windows, exact-anchor validation in the NV setting, or early-to-late response prediction.

Conclusion:
- foundational for method,
- not a competing paper-level claim.

### `literature/The nitrogen-vacancy colour centre in diamond.pdf` and `literature/NV-Center hamiltonian.full.pdf`

- These are background references for NV physics and Hamiltonian structure.
- They motivate the electronic-spin subspace and the `13C` bath context.
- They do not occupy a repeated-reset nonequilibrium forward-modeling claim.

Conclusion:
- essential background,
- not novelty blockers.

### `literature/Optimal control of a spin bath.pdf` (`Dong 2019`)

- Strong overlap on interacting spin baths and pulse-aware control.
- The paper is control-oriented, not a repeated optical-reset cycle study.
- It does not use the present clustered Breuer repeated-cycle solver framing.

Conclusion:
- this blocks a generic “controlled interacting bath” claim,
- but it does not eliminate a reset-driven nonequilibrium claim with exact cycle anchors.

### `Jerger 2023` (`PRX Quantum 4, 040315`)

- Demonstrates experimentally that bath polarization can be detected through NV spin dynamics.
- This is directly relevant because it shows bath-state readout is experimentally meaningful.
- It does not provide our microscopic repeated-reset forward map or a clustered stochastic repeated-cycle solver.

Conclusion:
- strong motivation,
- not a direct overlap.

### `PRX Quantum 5, 020334 (2024)`

Source checked: APS entry for [PRX Quantum 5, 020334 (2024)](https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.5.020334), titled *Sensing Coherent Nuclear Spin Dynamics with an Ensemble of Paramagnetic Nitrogen Spins*.

- This paper studies coherent spin-environment signatures in diamond and is clearly close in spirit.
- Its physical focus is P1-center sensing of nuclear-spin dynamics, not a repeated-reset `NV + 13C` clustered Breuer simulation platform.
- It does not occupy the exact-anchor repeated-cycle solver-validity layer.

Conclusion:
- nearby experiment-facing motivation,
- not the same computational claim.

### `arXiv:2301.05079`

Current repo bibliography title:
- *Deep learning enhanced noise spectroscopy of a spin qubit environment*.

- This occupies the inverse-characterization / learned-inference direction.
- It strengthens the case that prediction from observables matters.
- It does not make the forward repeated-reset microscopic solver claim.

Conclusion:
- relevant neighboring direction,
- our writing must avoid presenting the paper as a machine-learning inverse-characterization paper.

### `arXiv:2506.19259`

Current repo bibliography title:
- *High-throughput spin-bath characterization of spin-defects in semiconductors*.

- This is the closest neighboring strategic direction because it is characterization-oriented and microscopic.
- The main distinction is that our project is a repeated-cycle forward simulator with exact anchors and a Breuer-type clustered stochastic representation, not a throughput characterization pipeline.
- The paper claim should therefore stay narrow and avoid generic “high-throughput bath characterization” language.

Conclusion:
- closest strategic neighbor,
- important boundary condition for the abstract and introduction.

### Nearby `CCE/gCCE` benchmark literature

Relevant in-repo references:
- `Onizhuk2021`
- `Onizhuk2024`
- `docs/cce-positioning.md`

- These papers already occupy a large part of the cluster-benchmark landscape for interacting baths.
- They force the current manuscript to avoid “we outperform CCE” or “we are the new standard interacting-bath solver” claims.
- The remaining distinct angle is the combination of:
  - Breuer-style stochastic factorization,
  - explicit repeated reset / measurement cycles,
  - exact repeated-cycle anchors,
  - and an early-to-late response prediction problem tied to those cycles.

Conclusion:
- CCE/gCCE remain comparison literature and a claim boundary,
- not a strawman.

## Locked claim for this phase

The paper should stay locked to:

> In a localized dilute interacting `13C` regime, repeated NV reset produces measurable nonequilibrium bath response, clustered Breuer propagation captures it with exact-anchor support, and early-cycle observables predict later-cycle response.

### Why this remains plausibly novel enough

- It is not a generic interacting-bath claim.
- It is not a generic NV sensing claim.
- It is not a generic inverse-characterization claim.
- It uses the Breuer stochastic structure where repeated reset and conditional cycle propagation are actually central, rather than incidental.
- It keeps the scope local and exact-anchor supported instead of overclaiming broad materials realism.

## Writing rule for the paper draft

- If the widened core dataset keeps:
  - robustness pass fraction `>= 0.75`,
  - minimum held-out balanced accuracy `>= 0.70`,
  - benchmark gate true on every core slice,
  - and at least `3 / 4` core slices with strongest polarization span `> 1e-2`,
  then the locked claim above can stay in the abstract.
- If any of those fail, the abstract must downgrade to the localized/conditional wording immediately.
