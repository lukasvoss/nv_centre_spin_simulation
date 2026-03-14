# Nonequilibrium Reset Platform Scope

## Working flagship question

Can repeated NV interrogation, conditioned measurement, and reset drive a dilute interacting `13C` bath into long-lived non-stationary states with measurable signatures in later cycles?

## First-phase scope

- NV electronic spin plus random interacting `13C` bath.
- Conditioned projective measurement on the NV as the default nonequilibrium mechanism.
- Optical reset represented as a system-only reset map after measurement.
- Exact conditioned cycle anchors for small baths.
- Clustered Breuer repeated-cycle ensembles for larger baths.

## Current design rules

- Stay inside the `NV + 13C` realm for the first nonequilibrium phase.
- Do not add charge-state switching or P1-center physics yet.
- Treat CCE / gCCE as comparison literature, not as a target to beat.
- Keep all paper claims behind exact-anchor and numerical gates.

## First saved outputs

The first nonequilibrium phase should generate:

1. a metastability scan,
2. a reset-rate phase scan,
3. a nonequilibrium benchmark against exact anchors,
4. a simple inference study,
5. one combined Markdown / JSON report.

## Current status

- The stronger saved repeated-cycle benchmark now contains `24` exact-anchor cases and shows real cluster-refinement wins under reset dynamics.
- The redesigned inference study now uses early-cycle observables to predict a later-cycle response score from exact tail dynamics where available.
- The saved robustness scan now tests three neighboring shell slices, and all three pass the full gate set.
- The manuscript has been pivoted to the nonequilibrium story rather than the older validity-only story.

## Current boundaries

- The current positive result is still a localized few-spin regime study, not a broad materials-level map.
- The best inference rule is promising but still based on a modest held-out seed set.
- The next phase should widen the seed pool and bath-size coverage rather than only polishing the paper text.
