# Python Verification Findings

This report summarizes the results produced by the Python verification harness in `verification/` and the machine-readable output in `docs/verification-results.json`.

## Verdict

The archived MATLAB numerics are **partly correct, but not uniformly trustworthy as written**.

The strongest conclusions are:

- The small two-spin jump benchmark from `Test_Jumps_H_I.m` passes the intended sanity check:
  the sample-mean product state converges toward a norm of `1` and toward the exact unitary state.
- `Simulation_normal.m` does **not** cleanly pass that sanity check in faithful MATLAB mode.
  It becomes well-behaved after correcting the bookkeeping and normalizing the comparison setup.
- `Simulation_Meanfield.m` remains **mixed** even after correction:
  its sample-mean norm is close to `1`, but the state error does not improve fast enough to count as convincing convergence under the agreed thresholds.
- The higher-spin `s = 5/2` scripts behave much better:
  both the jump and mean-field variants support convergence in both faithful and corrected modes.
- The NV Hamiltonian script is deterministic and unitary:
  norms are preserved exactly, but the MATLAB-style endpoint-inclusive loop propagates one time step too far.

## Convergence Results

### Core two-spin suite

Reference thresholds:

- support requires at least `2x` median error improvement from smallest to largest sample size,
- and largest-sample median norm gap below `5e-2`.

Results:

- `Test_Jumps_H_I.m`, faithful:
  `Supports convergence`
  Largest-sample median norm gap: `1.120698e-02`
  Error improvement factor: `7.589x`

- `Test_Jumps_H_I.m`, reference:
  `Supports convergence`
  Largest-sample median norm gap: `8.883026e-03`
  Error improvement factor: `7.106x`

- `Simulation_normal.m`, faithful:
  `Mixed`
  Largest-sample median norm gap: `1.252687e-01`
  Error improvement factor: `7.857x`

- `Simulation_normal.m`, reference:
  `Supports convergence`
  Largest-sample median norm gap: `8.883026e-03`
  Error improvement factor: `7.106x`

- `Simulation_Meanfield.m`, faithful:
  `Mixed`
  Largest-sample median norm gap: `9.928744e-03`
  Error improvement factor: `1.510x`

- `Simulation_Meanfield.m`, reference:
  `Mixed`
  Largest-sample median norm gap: `7.273789e-03`
  Error improvement factor: `1.582x`

Interpretation:

- The normal jump implementation is broadly sound in the clean benchmark setting.
- The longer `Simulation_normal.m` script is contaminated by script-level inconsistencies, not by a fundamental collapse of the jump method.
- The mean-field implementation needs more scrutiny. Its norm behavior is fine, but its convergence toward the exact state is weak in the tested setup.

### Higher-spin suite

Reference thresholds:

- support requires at least `2x` median error improvement,
- and largest-sample median norm gap below `1e-1`.

Results:

- `VariableDimensions_Jumps.m`, faithful:
  `Supports convergence`
  Largest-sample median norm gap: `9.402879e-03`
  Error improvement factor: `9.418x`

- `VariableDimensions_Jumps.m`, reference:
  `Supports convergence`
  Largest-sample median norm gap: `9.278823e-03`
  Error improvement factor: `9.976x`

- `VariableDimensions_Meanfield.m`, faithful:
  `Supports convergence`
  Largest-sample median norm gap: `9.402879e-03`
  Error improvement factor: `9.418x`

- `VariableDimensions_Meanfield.m`, reference:
  `Supports convergence`
  Largest-sample median norm gap: `9.278823e-03`
  Error improvement factor: `9.976x`

Interpretation:

- The higher-spin benchmark appears numerically healthy under the current `s = 5/2` setup.
- The jump and mean-field results are numerically identical in this harness for the archived setup. My inference is that the chosen initial state and operator structure make the mean-field correction effectively inactive here.

### NV deterministic suite

Results:

- `14N` Hamiltonian:
  Hermitian: `True`
  Maximum imaginary eigenvalue component: `9.998285e-32`
  Final-state norm in faithful mode: `1.0`
  Final-state norm in reference mode: `1.0`
  Faithful vs reference exact-state delta: `5.946623e-02`

- `15N` Hamiltonian:
  Hermitian: `True`
  Maximum imaginary eigenvalue component: `6.162976e-33`
  Final-state norm in faithful mode: `1.0`
  Final-state norm in reference mode: `1.0`
  Faithful vs reference exact-state delta: `2.639797e-02`

Interpretation:

- The NV Hamiltonian construction is internally consistent as a deterministic exact propagator.
- The endpoint-inclusive MATLAB loop changes the final state noticeably, even though it does not break norm preservation.

## Confirmed Script Issues

- **Off-by-one propagation step**
  Multiple MATLAB scripts build `t = 0:dt:t_max` and then loop `n = numel(t)` times, which performs one extra propagation step.
  Confirmed exact-state deltas:
  `1.224736e-02` for the two-spin exact benchmark,
  `1.999998e-03` for the higher-spin exact benchmark,
  `5.946623e-02` for NV with `14N`,
  `2.639797e-02` for NV with `15N`.

- **Reversed Kronecker ordering in `Simulation_Meanfield.m`**
  The archived script stores `Phi = kron(chi, psi)` instead of the `kron(psi, chi)` ordering used elsewhere.
  Confirmed exact matched-input delta after correcting the script bookkeeping:
  `1.414231e+00`.
  The matched-input stochastic sample-mean delta at the largest sample size is similarly large:
  `1.418613e+00`.

- **Inconsistent comparison setup across core scripts**
  `Simulation_normal.m` does not use the same `chi` initial state or the same final time as `Test_Jumps_H_I.m` and `Simulation_Meanfield.m`.
  This matters:
  `Simulation_normal.m` is only `Mixed` in faithful mode, but the normalized reference version supports convergence.

- **Duplicate trace metric**
  The scripts often track both `||<Phi>||` and `tr(<Phi><Phi|)`.
  These are not independent diagnostics:
  for any vector `Phi`, `tr(Phi Phi^\dagger) = ||Phi||^2`.
  The harness confirms the identity gap is numerically zero.

- **Wrong denominator in `Simulation_normal.m` observable bookkeeping**
  The script computes the `chi` spin expectation with `1 / ||psi||^2` instead of `1 / ||chi||^2`.
  In the archived symmetric benchmark this is numerically inert:
  maximum observed difference `4.440892e-16`,
  maximum norm mismatch between `psi` and `chi` `8.881784e-16`.
  So this is still a bug, but it is not what breaks the main convergence check in the current setup.

## Practical Conclusion

If you want a trustworthy Python starting point, the best recovered baseline is:

1. the exact two-spin unitary benchmark,
2. the plain two-spin jump benchmark,
3. the higher-spin benchmark,
4. only then the mean-field variants.

The core mean-field script should be treated as **research code that needs re-derivation and re-validation**, not as a clean reference implementation.

## How To Reproduce

Run:

```bash
python3 -m unittest discover -s tests -v
python3 -m verification.run --suite all --mode both --json-out docs/verification-results.json
```

The JSON file contains the full per-suite and per-sample-size output used for this report.
