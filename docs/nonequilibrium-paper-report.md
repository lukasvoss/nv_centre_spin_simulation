# Paper-First Nonequilibrium NV-13C Dataset Report

## Summary

- Main slice label: tight-strong
- Core robustness pass fraction: 0 / 4 = 0.000
- Minimum held-out inference balanced accuracy: 0.543
- Strong-span slices above 1.0e-02: 4 / 4
- Paper gate passed: False
- Recommended claim: In a localized dilute interacting 13C regime, repeated NV reset produces promising nonequilibrium bath response, but the current robustness is still conditional rather than broad.

## Robustness Rows

- tight-strong: span=2.399e-01, inference=0.555, jump 2>1 count=52, mean-field 2>1 count=82, all gates=False
- nearby-mid: span=1.875e-01, inference=0.555, jump 2>1 count=32, mean-field 2>1 count=91, all gates=False
- broader-shell: span=8.678e-02, inference=0.543, jump 2>1 count=30, mean-field 2>1 count=82, all gates=False
- outer-shell: span=3.607e-02, inference=0.543, jump 2>1 count=18, mean-field 2>1 count=75, all gates=False

## Runtime Summary

- Fastest median seconds/sample: solver=jump, c=2, N=2, value=5.700e-03
- Slowest median seconds/sample: solver=mean_field, c=1, N=6, value=2.131e-01

