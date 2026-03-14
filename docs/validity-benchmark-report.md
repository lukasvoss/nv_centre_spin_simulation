# Interacting-Bath Validity Benchmark Report

## Summary

- Exact benchmark cases: 36
- Headline: cluster sizes 2 and 3 both improve jump accuracy on subsets of the exact-anchor benchmark
- Strongest improvement case: jump 1→2 for hahn with N=6, seed=1, samples=32, ratio=1.07
- Strongest jump 1→2 case: jump 1→2 for hahn with N=6, seed=1, samples=32, ratio=1.07
- Strongest jump 2→3 case: jump 2→3 for hahn with N=4, seed=1, samples=8, ratio=1.06
- Recommended claim: benchmark supports a validity-focused paper: clustered solvers improve a subset of strong exact-anchor cases, with cluster size 3 best treated as a supplement because the gain is concentrated rather than median-dominant
- Runtime rows available: 23

## Pairwise Improvement Counts

- `jump` cluster 1→2: 15 / 36 exact cases
- `jump` cluster 2→3: 16 / 36 exact cases
- `mean_field` cluster 1→2: 17 / 36 exact cases
- `mean_field` cluster 2→3: 12 / 36 exact cases

## Median RMSE By Solver And Cluster Size

- `jump` cluster 1: median RMSE 8.878e-02 over 36 cases
- `jump` cluster 2: median RMSE 9.028e-02 over 36 cases
- `jump` cluster 3: median RMSE 8.831e-02 over 36 cases
- `mean_field` cluster 1: median RMSE 8.634e-02 over 36 cases
- `mean_field` cluster 2: median RMSE 8.794e-02 over 36 cases
- `mean_field` cluster 3: median RMSE 8.853e-02 over 36 cases
