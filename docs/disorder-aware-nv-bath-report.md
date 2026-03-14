# Disorder-Aware NV Bath Screening Report

## Summary

- Ramsey realizations: 12
- Solver-validity realizations: 16
- Strongest monotonic relation: `largest_coupling` vs `coherence_drop` (Spearman `0.926`, `p = 1.51e-05`).
- Best one-feature screening rule: classify a bath as few-spin-dominated when `coherence_drop` <= `2.77e-14`.
- Screening balanced accuracy against the top-quartile concentration-ratio target: `0.889`.
- Jump/mean-field disagreement correlates with concentration ratio (Spearman `-0.741`, `p = 0.00103`).
- Weak-regime median jump/mean-field coherence RMSE: `9.197570519209807e-09`.
- Strong-regime median jump/mean-field coherence RMSE: `3.2948042048886715e-10`.
- Exact small-bath anchors where jump beats mean-field: `0/8`.

## Notes

- This report only supports claims inside the independent-bath approximation used by the current code.
- Long-time spectral diffusion and full bath-bath dipolar physics remain out of scope for this model.
