# Figure Specification For The Interacting-Bath Stretch Paper

## Figure 1: Model And Workflow

Purpose:

- explain the physical model and the computational pipeline in one page-width figure

Contents:

- NV center at the origin
- random `13C` bath spins around it
- bath-bath interaction graph with weighted edges
- deterministic cluster partition example
- pulse timelines for Ramsey, Hahn, and CPMG-4
- analysis flow from geometry to screening label

Status:

- schematic only
- should be drawn manually or with a clean vector workflow after the numerical story is stable

## Figure 2: Exact Interacting-Bath Crossover

Purpose:

- establish that bath-bath interactions qualitatively reshape the survival of few-spin fingerprints

Contents:

- exact coherence traces for a fixed small bath under several `lambda_bb` values
- at least one Ramsey panel
- at least one Hahn echo panel
- one realization chosen for strong few-spin structure at `lambda_bb = 0`

Acceptance criterion:

- the crossover is visually obvious enough that the later screening story is motivated

## Figure 3: Disorder-To-Fingerprint Map

Purpose:

- connect microscopic disorder descriptors to pulse-visible fingerprint strength

Contents:

- scatter or density plot of the strongest descriptor against the fingerprint metric
- color-code by `n_bath`, `lambda_bb`, or cluster class as needed
- include binned medians and confidence intervals if the cloud is noisy

Acceptance criterion:

- at least one relation remains strong across more than one parameter slice

## Figure 4: Ramsey-Based Screening Performance

Purpose:

- show that cheap short-time Ramsey features predict whether echo-visible few-spin structure survives

Contents:

- held-out evaluation of the screening rule
- balanced accuracy or AUC with uncertainty bars
- optional calibration or score distribution panel
- comparison against a naive baseline such as random guessing or a single trivial descriptor threshold

Acceptance criterion:

- performance remains above the declared minimum gate on held-out seeds

## Figure 5: Solver Validity And Cluster Ablation

Purpose:

- justify the clustered solver and make approximation limits explicit

Contents:

- exact vs cluster-size-`1` vs cluster-size-`2`
- jump vs mean-field where informative
- error vs sample count on one strong and one weak interacting case
- optional inset showing the exact-anchor sector used in the comparisons

Acceptance criterion:

- cluster size `2` shows a genuine improvement somewhere important

## Figure 6: Runtime And Scaling

Purpose:

- explain why the clustered stochastic method is worth using

Contents:

- runtime vs `n_bath`
- runtime vs cluster size
- runtime vs pulse sequence
- exact-anchor cost shown for comparison

Acceptance criterion:

- the figure shows a practical computational tradeoff, not only raw slowdown

## Tables

### Table 1: Novelty Matrix

- condensed version of `docs/novelty-matrix.md`

### Table 2: Parameter Table

- `n_bath`
- `r_min`
- `r_max`
- `B_z`
- `dt`
- `t_max`
- `lambda_bb`
- sequence
- sample counts

### Table 3: Screening Summary

- best feature set
- held-out performance
- uncertainty intervals
- parameter-slice robustness

### Table 4: Solver Validity Summary

- exact-anchor cases
- error metrics
- whether cluster size `2` beats cluster size `1`

## Plot production rules

- Every plot must be generated from saved JSON or NPZ study outputs.
- Do not use hand-edited data files.
- Keep axis labels in physics notation and include units where applicable.
- Save publication plots under `paper/figures/` once the story is stable.
