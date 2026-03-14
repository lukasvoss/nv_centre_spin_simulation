# Interacting-Bath Paper Scope

## Working title

Microscopic pre-screening of NV centers for pulse-visible few-spin fingerprints in interacting `13C` baths

Current recommended pivot title after the first saved interacting-bath results:

Validity limits and computational tradeoffs of clustered Breuer-type solvers for pulse-controlled interacting `13C` baths around NV centers

## Target article type

Theory / computation, experiment-facing

Likely venue class:

- `Physical Review A`
- `Physical Review B`
- `New Journal of Physics`

## Core question

Which short-time Ramsey observables can predict whether a random NV + `13C` bath realization will retain few-spin structure under Hahn echo or short CPMG control once bath-bath dipolar interactions are included?

## Minimum publishable claim

In the dilute interacting-`13C` regime addressed by this code:

- bath-bath dipolar interactions reshape whether few-spin fingerprints survive under echo control,
- a cluster-product Breuer solver maps that crossover more faithfully than the cluster-size-`1` approximation,
- and a small set of short-time Ramsey features can pre-screen promising NV realizations for more expensive pulse spectroscopy.

Current evidence status:

- The cluster-validity statement is supported.
- The screening statement is not yet supported strongly enough by the saved held-out study.
- The broader exact-anchor benchmark shows that cluster improvements are concentrated in a subset of stronger cases rather than appearing as a broad median shift.
- Until that changes, the paper should be written around validity and crossover first, with screening treated as exploratory or future work.

## Hard model limits

The paper must state these limits explicitly:

- Bath spins are `13C` spin-`1/2` nuclei.
- The bath-bath model is the secular dipolar Hamiltonian.
- Pulses are idealized instantaneous system-only rotations.
- The study is limited to short and intermediate times.
- No claim is made about full long-time spectral diffusion in realistic diamond lattices.
- No claim is made about quantitative experiment matching without further calibration.

## Main observables

### Screening inputs from short-time Ramsey

- coherence drop
- coherence floor drop
- early decay rate
- initial curvature
- backflow / non-monotonicity score
- `S_z` drift

### Target outputs from pulse-controlled traces

- echo revival amplitude
- echo non-monotonicity / fingerprint score
- whether a few-spin fingerprint survives after uncertainty quantification

## Main microscopic descriptors

- largest NV-bath coupling
- concentration ratio
- top-3 coupling weight
- nearest-neighbor gap
- minimum distance
- mean distance
- bath-bath / central-coupling ratio

## Study structure

### Part I: exact small-bath crossover

- Use exact propagation for interacting baths with `N <= 6` for Ramsey and Hahn echo where feasible.
- Show how increasing `lambda_bb` destroys or reshapes few-spin fingerprints.

### Part II: clustered stochastic solver

- Compare cluster-size `1` and cluster-size `2`.
- Add cluster-size `3` as a supplement-style ablation, not as the main method.
- Record jump and mean-field results without assuming in advance which is better.
- Use exact anchors to determine which statements are actually defensible.

### Part III: screening task

- Use short Ramsey traces as cheap input features.
- Label a realization by whether echo-visible few-spin structure survives.
- Evaluate the screening rule on held-out geometry seeds.

## Main-paper figure set

1. Model and workflow schematic.
2. Exact small-bath interacting crossover under Ramsey and Hahn echo.
3. Disorder-to-fingerprint map.
4. Ramsey-based screening performance on held-out disorder realizations.
5. Solver-validity and cluster-ablation figure.
6. Runtime / scaling figure.

## Required acceptance gates before drafting the full manuscript

- The novelty matrix still supports a distinct claim.
- Exact small-bath data shows a visible interaction-driven crossover.
- Cluster size `2` improves over cluster size `1` on at least one exact-anchor case.
- The screening rule is stable on held-out seeds with uncertainty bars.
- All main figures can be regenerated from checked-in manifests.
