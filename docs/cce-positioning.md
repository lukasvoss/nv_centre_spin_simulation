# CCE / gCCE Positioning Note

## Purpose

This note fixes the claim boundary for the current interacting-bath paper direction.

The repo now contains an interacting-bath clustered Breuer workflow. That is **not** enough to claim novelty by itself, because nearby literature already covers interacting spin baths, cluster-based methods, and exact-comparison studies for central-spin problems.

## Closest neighboring literature

- `literature/Optimal control of a spin bath.pdf`
  - Strong overlap on interacting spin baths and pulse-controlled dynamics.
  - This is the main local reminder that a control-oriented paper is already too occupied.
- `arXiv:2312.01205`
  - Cluster-correlation-expansion treatment of central-spin decoherence with interacting dissipative baths.
  - Strong overlap on interacting-bath dynamics and approximation benchmarking.
- `PRX Quantum 2, 010311 (2021)`
  - gCCE-style exact-comparison work in a central-spin setting.
  - Strong overlap on small-system validation and cluster-based approximation quality.
- `arXiv:1104.2546`
  - Early NV random-bath sensing context.
  - Useful for framing disorder sensitivity, but not a clustered-solver paper.

## What we should not claim

- Do not claim novelty in "simulating interacting NV baths".
- Do not claim novelty in "using pulse sequences in an NV spin bath".
- Do not claim that the present code outperforms CCE or gCCE generically.
- Do not claim that screening of promising NV centers is already established by the current saved numerics.

## What remains plausibly publishable

The strongest current claim is narrower:

> Exact-anchor validity limits and computational tradeoffs of clustered Breuer-type stochastic solvers for pulse-controlled interacting NV-`13C` bath dynamics.

That claim stays distinct only if the paper keeps all three points visible:

1. The stochastic factorization is Breuer-type rather than a standard CCE construction.
2. The evidence is anchored by exact small-bath cases with explicit cluster-size ablations.
3. The conclusion is about **validity limits and practical tradeoffs**, not about replacing CCE-style methods across the board.

## Current writing rule

Until a direct head-to-head with a real CCE implementation exists, the manuscript should use CCE / gCCE papers as positioning references and as motivation for why exact-anchor validation matters, but it should avoid algorithmic superiority claims.
