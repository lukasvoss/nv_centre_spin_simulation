# Nonequilibrium Supplement Plan

## Purpose

This document fixes what should move into the supplement once the paper-grade dataset is frozen.

The main paper should stay compact and centered on:

1. the repeated-reset protocol,
2. the main exact-anchor benchmark,
3. the early-to-late response figure,
4. the core robustness summary,
5. and the runtime/cost figure.

Everything else should be staged for the supplement.

## Supplement sections

### 1. Additional shell slices

- extra shell windows beyond the core paper set,
- especially any slices that are weaker or mixed,
- so the paper does not hide where the story degrades.

### 2. larger-bath approximate-only extension

- `N_bath = 4, 6` extension datasets,
- no exact-anchor overclaim,
- trend-only interpretation,
- explicit note that these runs support scale/trend discussion rather than exact validation.

### 3. Convergence details

- sample-count sensitivity for metastability, benchmark, and inference observables,
- seeded reproducibility checks,
- any skip/resume behavior relevant for long runs.

### 4. Extra benchmark tables

- full per-slice cluster-ablation counts,
- solver-wise coherence and polarization RMSE summaries,
- any cases where cluster size `3` improves on cluster size `2`.

### 5. Additional pulse and reset details

- any extra Ramsey/Hahn slices not used in the main text,
- reset-probability sweeps that are informative but too detailed for the main paper,
- any sequence-level asymmetries between Ramsey and Hahn traces.

## Main-paper vs supplement boundary

### Keep in the main paper

- one parameter table,
- one robustness summary table,
- one main exact-anchor benchmark figure,
- one main inference figure,
- one runtime figure,
- the strongest metastability traces.

### Move to the supplement

- large tables of slice-by-slice raw counts,
- extra parameter sweeps,
- approximate-only larger-bath runs,
- additional convergence plots,
- extra figure variants that do not materially change the main claim.

## Rule for this phase

Do not promote a supplementary result into the abstract or title unless it survives the same gates as the main core dataset.
