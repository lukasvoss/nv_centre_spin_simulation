# Vision: Mesoscopic Quantum Signatures in Reset-Driven ¹³C Baths Around NV Centers

> **Purpose of this document**: Strategic reference for all further development on this project. Every code change, analysis run, or manuscript edit should be traceable to a priority listed here. This file is intended to be read by Claude Code (or any AI coding assistant) as persistent context when working on the repository.

---

## Current state of the manuscript

The paper has three core results from exact many-body propagation and a clustered Breuer-type stochastic solver:

1. **Spectrally structured polarization drift** — Hahn echo produces the largest reset-driven bath polarization span (0.64), exceeding Ramsey (0.31) and CPMG (0.44–0.51).
2. **Measurement-induced bath entanglement** — Partial-transpose negativity reaches 0.49 (near-maximal for spin-½ pairs), insensitive to reset probability. Null-model controls confirm the NV mediates the entanglement.
3. **Finite-size decoherence exponent** — Stretched-exponential exponents n ≈ 0.71–0.96, far from the thermodynamic-limit prediction n = 3.

### Critical weaknesses identified by expert review

| Weakness | Severity | Status |
|----------|----------|--------|
| Bath sizes limited to N = 2–4 for published exponent results | **Blocking** | Manifests ready for N = 5–6 but not yet run |
| Only 3 disorder seeds for coherence study | **Blocking** | 24-seed manifest prepared but not executed |
| Clustered Breuer solver underestimates T₂ by 4–30× with no convergence analysis | **Major** | Bias documented but not systematically characterized |
| No benchmark against community-standard gCCE (PyCCE) | **Major** | Not started |
| No multipartite entanglement measures (only pairwise negativity) | **Moderate** | Not implemented |
| Mesoscopic framing does not acknowledge prior use of the term | **Moderate** | Needs rewriting |
| No connection to experimentally characterized bath geometries | **Moderate** | Not started |
| Secular approximation not explicitly justified | **Minor** | Needs a paragraph + optional non-secular check |

---

## Target venues (in order of ambition)

1. **PRL** — If the entanglement reset-insensitivity result holds at N = 5–6 with full averaging, presented as a standalone finding with theoretical explanation.
2. **PRX Quantum** — Full paper with clustered solver convergence analysis and demonstration of a regime where it outperforms CCE for non-unitary dynamics.
3. **PRA** — Regular article with N = 2–6 exact results, 24-seed averaging, PyCCE benchmark, and multipartite entanglement.

---

## Research priorities

Priorities are ordered by impact on publication readiness. Each priority has specific tasks, acceptance criteria, and notes for implementation.

---

### PRIORITY 1: Expand bath size and disorder averaging

**Why**: This is the single highest-impact improvement. It transforms the decoherence exponent analysis from 3 unreliable data points to a 5–6 point trend with meaningful error bars, and makes the "mesoscopic" label defensible.

**Tasks**:

1. **Run exact propagation for N = 5 (dim = 96) and N = 6 (dim = 192)**
   - Use existing experiment manifest infrastructure
   - Expected runtime: 5–20 hours per configuration
   - Store results in `docs/` following existing conventions
   - Track all seeds, parameters, and wall-clock times

2. **Complete 24-seed disorder averaging for coherence study**
   - Execute the prepared 24-seed manifest (`experiments/manifests/`)
   - For each seed: fit stretched exponential, record T₂, n, R², and fit covariance
   - Report seed-level distributions (median, IQR, std) not just point estimates

3. **Plot n(N) trend with error bars from full disorder ensemble**
   - x-axis: N_bath (2, 3, 4, 5, 6)
   - y-axis: stretched-exponential exponent n
   - Error bars: seed-level standard deviation
   - Include dashed line at n = 3 (thermodynamic limit)
   - Include gCCE comparison points when available (see Priority 2)

4. **Clustered Breuer solver: systematic cluster-size convergence**
   - For N = 4, 6, 8, 10: run with cluster sizes k = 1, 2, 3 (and k = 4 where feasible)
   - Plot T₂(k) / T₂(exact) vs. k for each N to characterize convergence rate
   - If error is not controllable with k, honestly characterize the solver as providing lower bounds

**Acceptance criteria**:
- Exact results for N = 5, 6 complete with ≥ 24 seeds
- n(N) plot with error bars showing clear trend (monotonic or non-monotonic, either is publishable)
- Cluster-size convergence plot for at least 3 values of N

**Implementation notes**:
- The exact propagator uses `scipy.linalg.expm` for the matrix exponential. At N = 6 (dim 192), this is a 192×192 matrix — well within scipy's capabilities.
- Consider parallelizing across seeds using Python's `multiprocessing` or `joblib`.
- Results feed directly into Figures 5, 6, 13 of the manuscript.

---

### PRIORITY 2: Benchmark against PyCCE (gCCE)

**Why**: The absence of comparison to the community-standard tool (PyCCE by Onizhuk & Galli) is a glaring gap. Referees will ask for it. More importantly, gCCE **cannot compute bath-bath entanglement** — establishing this distinction is the strongest methodological argument for the paper.

**Tasks**:

1. **Install PyCCE and configure for the same bath geometries**
   - PyCCE is pip-installable: `pip install pycce`
   - Documentation: https://pycce.readthedocs.io
   - Use the same random bath configurations (seeds) as exact propagation
   - Match coupling parameters, magnetic field, DD sequences

2. **Run gCCE at orders 2, 3, 4 for N = 2–6**
   - Compare coherence decay L(t) with exact propagation
   - Fit stretched exponentials to gCCE results
   - Compute RMSE relative to exact for each gCCE order

3. **Three-way comparison table/figure**
   - Exact vs. gCCE-k vs. clustered Breuer for matching configurations
   - Columns: T₂, n, R², RMSE-to-exact
   - Key question: does gCCE match exact where clustered Breuer does not?

4. **Explicitly state what gCCE cannot compute**
   - Bath-bath entanglement (pairwise negativity) — requires full reduced density matrix
   - Post-measurement bath state — gCCE tracks coherence, not conditioned states
   - Reset-driven nonequilibrium bath response across cycles
   - Add a paragraph to the Methods section making this distinction

**Acceptance criteria**:
- gCCE results for ≥ 3 bath sizes with ≥ 3 gCCE orders
- Comparison figure in the manuscript
- Clear statement of what information exact/Breuer provides that gCCE cannot

**Implementation notes**:
- PyCCE expects bath spins with positions, gyromagnetic ratios, and coupling tensors. The codebase already computes these from the dipolar formula — write a thin adapter layer.
- PyCCE's `Simulator` class handles Hahn echo, CPMG, etc. natively.
- This comparison is also useful for validating the codebase itself (cross-check exact propagation against an independent tool).

---

### PRIORITY 3: Sharpen the entanglement result

**Why**: Measurement-induced bath entanglement is the paper's strongest novelty claim and the most likely result to generate broad interest. It must be bulletproof.

**Tasks**:

1. **Cite and distinguish from Schwartz et al. 2017**
   - Paper: Schwartz, Schmidgall, Gantz, Togan, Kessler, Markham, Twitchen, Hanson, "Purification of an unpolarized spin ensemble into entangled singlet pairs," Sci. Rep. 7, 603 (2017)
   - Key distinction: Schwartz et al. designed a specific protocol for maximal singlet fidelity. This work shows entanglement emerges generically under standard sensing cycles.
   - Also cite: Pfaff et al., Nat. Phys. 9, 29 (2013) — entanglement-by-measurement with NV; Bartling et al., PRX 12, 011048 (2022) — intrinsic spin-pair qubits; Klotz et al., Nat. Commun. (2026) — bipartite nuclear entanglement mediated by SiV

2. **Implement multipartite entanglement measures for N ≥ 3**
   - For N = 3 bath spins: compute the **three-tangle** (residual tangle) from the full 3-qubit reduced density matrix
   - For N ≥ 3: compute **minimum bipartite negativity across all bipartitions** (simplest multipartite witness)
   - Optional: implement a genuine multipartite entanglement (GME) witness based on partial-transpose criteria
   - Add these as new observables in the experiment pipeline

3. **Map negativity buildup dynamics**
   - Plot negativity vs. cycle index for different bath sizes (N = 2–6)
   - Characterize: does it saturate? Oscillate? Grow monotonically?
   - Plot steady-state negativity vs. bath coupling geometry (parameterized by mean NV-¹³C coupling strength)

4. **Explore the reset-insensitivity mechanism**
   - Provide an analytic argument for why reset (which acts only on NV) preserves bath-bath entanglement
   - Consider a simple N = 2 model where the mechanism can be worked out analytically
   - This could become the theoretical backbone for a PRL-level claim

5. **Extend null-model controls**
   - Current: gNV-bath = 0 eliminates entanglement (good)
   - Add: initial bath state is maximally mixed (thermal) — does entanglement still emerge?
   - Add: replace conditioned measurement with unconditional trace — does entanglement persist?
   - These controls distinguish measurement-induced from interaction-induced entanglement

**Acceptance criteria**:
- Schwartz et al. 2017 and related work cited with clear distinction
- At least one multipartite measure computed for N = 3–4
- Negativity dynamics plotted for N = 2–6
- At least one additional null-model control beyond gNV-bath = 0

**Implementation notes**:
- The three-tangle requires computing the concurrence of all two-qubit reduced states and the three-qubit state. See Coffman, Kundu, Wootters, PRA 61, 052306 (2000).
- The full bath reduced density matrix is already computed for negativity — extending to multipartite measures is a matter of implementing the witness formulas, not new propagation.
- For the analytic argument: in the N = 2 case, the post-measurement bath state after tracing out the NV can be written in closed form. The reset operation ρ_NV → |0⟩⟨0| tensored with the (unchanged) bath state preserves all bath-bath correlations by construction.

---

### PRIORITY 4: Reframe the mesoscopic narrative

**Why**: "Mesoscopic spin bath" is not a new concept — de Lange et al. (2012), Imamoglu et al. (2003), and others used it before. The paper must position itself as providing the first systematic theoretical characterization of protocol-dependent quantum bath response in this regime, not as discovering the regime.

**Tasks**:

1. **Rewrite Introduction §I paragraphs 2–3**
   - Acknowledge prior use of "mesoscopic" language in NV context
   - Cite: de Lange et al., Sci. Rep. 2, 382 (2012); Imamoglu et al., PRL 91, 017402 (2003); Taylor et al., PRL 90, 206803 (2003)
   - Frame the contribution as: "While the mesoscopic nature of NV spin baths has been recognized experimentally, no prior theoretical work has systematically characterized how standard measurement protocols generate nonequilibrium bath states with genuine quantum correlations in this regime."

2. **Connect to quantum-dot mesoscopic spin physics**
   - Cite Gangloff et al., Science 364, 62 (2019) and Science 378, 1169 (2022)
   - These demonstrate single-spin-level control of mesoscopic nuclear ensembles in quantum dots
   - Cross-platform connection broadens appeal

3. **Connect to quantum stochastic resetting literature**
   - Cite Carollo et al., PRB 104, L180302 (2021) — non-equilibrium states through stochastic resetting
   - The reset protocol in this manuscript is a physical realization of quantum stochastic resetting
   - This framing connects to a growing theoretical community

4. **Revise Discussion §V.A accordingly**

**Acceptance criteria**:
- Introduction acknowledges prior mesoscopic terminology
- At least 3 new cross-disciplinary citations
- Clear statement of what is new about this work's mesoscopic contribution

---

### PRIORITY 5: Strengthen decoherence exponent analysis

**Why**: The exponent result is the weakest of the three core claims but becomes strong with more data and proper contextualization.

**Tasks**:

1. **Contextualize against existing finite-size predictions**
   - Yang and Liu (PRB 78, 085315, 2008) predicted n = 3 for Hahn echo in dilute 3D baths
   - But this applies when pair flip-flops dominate and the bath is effectively infinite
   - At N = 2–4, none of these conditions hold
   - The correct comparison: "What does CCE predict for these specific small configurations?" (see Priority 2)

2. **Add exponent comparison across DD sequences**
   - Currently only shown for Hahn echo
   - Run for Ramsey, CPMG-2, CPMG-4 and plot n(sequence) at fixed N
   - Connect to filter-function formalism: different sequences probe different spectral regions → different effective exponents

3. **Address ensemble-averaging procedure sensitivity**
   - Cite Ghassemizadeh et al. (arXiv:2404.08388, 2024) — T₂ values are sensitive to averaging and fitting procedures
   - Cite Bauch et al. (PRB 102, 134210, 2020) — measured n ≈ 1.37 for NV ensembles
   - Report both individual-seed fits and ensemble-averaged fits
   - Compare: average of individual n values vs. n from fitting the averaged coherence curve

4. **Plot n(N) with comparison to known limits**
   - Dashed lines at n = 1 (simple exponential), n = 2 (Gaussian), n = 3 (dilute 3D)
   - If non-monotonic trend persists at N = 5–6, discuss as genuine finite-size physics

**Acceptance criteria**:
- Exponents reported for all DD sequences
- Individual-seed and ensemble-averaged fits both shown
- n(N) plot with ≥ 5 data points and error bars

---

### PRIORITY 6: Connect to experimental observables

**Why**: Strengthens the paper's relevance and provides testable predictions.

**Tasks**:

1. **Use experimentally characterized bath geometries**
   - van de Stolpe et al., Nat. Commun. 15, 2006 (2024) — mapped 50 coupled ¹³C spins around single NV with full coupling tensors
   - Extract a 4–6 spin sub-cluster from their published data
   - Run exact propagation with these real geometries instead of random draws
   - Even 1–2 experimental configurations would dramatically strengthen the paper

2. **Make explicit predictions for Jerger et al. (2023) geometry**
   - Jerger et al., PRX Quantum 4, 040315 (2023) — detected sensing-induced bath polarization via quantum-quench phase shifts
   - If their bath geometry is published, simulate it directly
   - If not, simulate configurations consistent with their reported coupling strengths

3. **Convert all results to physical units consistently**
   - Currently uses ν₀ = 10⁵ Hz (1 time unit = 10 μs)
   - Ensure all figures have dual axes or explicit unit conversions
   - T₂ in μs, couplings in kHz, distances in Å

**Acceptance criteria**:
- At least one experimentally characterized bath geometry simulated
- Physical units on all quantitative figures

---

### PRIORITY 7: Address secular approximation

**Why**: Minor but a referee will ask.

**Tasks**:

1. **State the magnetic field explicitly in the manuscript**
   - The secular approximation is valid when the Zeeman splitting greatly exceeds the hyperfine coupling
   - Typical NV experiments at B ~ 300–500 G have ω_L(¹³C) ~ 300–500 kHz, well above the strongest couplings in the model (< 200 kHz at r > 3 Å)

2. **Optional: run one configuration with non-secular terms included**
   - Add the non-secular (flip-flop) terms to the bath-bath Hamiltonian
   - Compare coherence decay with and without non-secular terms
   - If the difference is < 1%, state this as justification; if not, discuss

3. **Cite Zhang, Ma, and Liu (PRB 102, 245303, 2020)**
   - They developed modified CCE for clock transitions where non-secular terms cause standard CCE to diverge
   - Clarifies when the approximation matters and when it doesn't

**Acceptance criteria**:
- Magnetic field stated explicitly
- One-paragraph justification of secular approximation
- Optional non-secular comparison

---

## Key literature to cite (additions to current reference list)

### Methodology and competing approaches
- Onizhuk & Galli, "PyCCE: A Python Package for CCE Simulations," Adv. Theory Simul. 4, 2100254 (2021)
- Li et al., "Numerically exact quantum dynamics with tensor networks: Predicting decoherence of interacting spin systems," arXiv:2509.20604 (2025)
- Ryan et al., "On the challenge of simulating dipolar contributions to spin relaxation with gCCE methods," arXiv:2602.14613 (2026)
- Zhang, Ma, Liu, PRB 102, 245303 (2020) — non-secular CCE

### Measurement-induced entanglement
- Schwartz et al., "Purification of an unpolarized spin ensemble into entangled singlet pairs," Sci. Rep. 7, 603 (2017)
- Pfaff et al., "Demonstration of entanglement-by-measurement of solid-state qubits," Nat. Phys. 9, 29 (2013)
- Bartling et al., "Entanglement of spin-pair qubits with intrinsic dephasing times exceeding a minute," PRX 12, 011048 (2022)
- Klotz et al., "Bipartite entanglement in a nuclear spin register mediated by a quasi-free electron spin," Nat. Commun. (2026)

### Mesoscopic spin bath context
- de Lange et al., "Controlling the quantum dynamics of a mesoscopic spin bath in diamond," Sci. Rep. 2, 382 (2012)
- Gangloff et al., Science 364, 62 (2019); Science 378, 1169 (2022) — quantum-dot mesoscopic nuclear control
- Carollo et al., PRB 104, L180302 (2021) — non-equilibrium states through stochastic resetting

### Decoherence exponent context
- Yang & Liu, Rep. Prog. Phys. 80, 016001 (2017) — comprehensive review of CCE theory
- Bauch et al., PRB 102, 134210 (2020) — measured n ≈ 1.37 for NV ensembles
- Ghassemizadeh et al., arXiv:2404.08388 (2024) — sensitivity of T₂ to averaging procedures
- Park et al., arXiv:2503.05404 (2025) — n varies with CPMG pulse number for P1 baths

### Experimental NV-¹³C
- van de Stolpe et al., Nat. Commun. 15, 2006 (2024) — mapped 50 coupled ¹³C spins
- Jerger et al., PRX Quantum 4, 040315 (2023) — detected sensing-induced bath polarization
- Abobeih et al., Nature 576, 411 (2019) — 10-qubit quantum register

### DD spectroscopy
- Álvarez & Suter, PRL 107, 230501 (2011) — measuring colored noise spectrum by DD

---

## Repository structure notes for Claude Code

When working on this codebase, be aware of:

```
nvcentre_spin_simulation/    # Main Python package
├── operators/               # Spin operators, Hamiltonians
├── models/                  # Bath geometry generation, coupling tensors
├── solvers/                 # Exact propagator, clustered Breuer solver
├── observables/             # Coherence, polarization, negativity, entropy
├── experiments/             # Experiment runners
├── analysis/                # Fitting, statistics, plotting
paper/                       # RevTeX4 manuscript
├── main.tex
├── sections/                # Individual .tex files per section
tests/                       # 92 unit tests (all passing)
experiments/manifests/        # JSON experiment manifests
verification/                # MATLAB cross-validation
docs/                        # Generated data files, benchmarks
```

### Key conventions
- **Frequency unit**: ω_unit = 2π × 10⁵ Hz. 1 time unit = 10 μs.
- **Coupling computation**: Point-dipole formula, expressed in ω_unit.
- **Disorder seeds**: Numpy random seeds for reproducible bath geometries.
- **Experiment manifests**: JSON files specifying all parameters for a run. The manifest runner handles execution and output.
- **Tests**: Run with `pytest tests/`. All 92 tests should pass before any PR.

### When implementing new features
1. Write the observable/analysis function in the appropriate subpackage
2. Add unit tests in `tests/`
3. Create or update an experiment manifest in `experiments/manifests/`
4. Run the manifest, store results in `docs/`
5. Update plotting scripts in `analysis/`
6. Update manuscript figures in `paper/`

---

## Success criteria for publication readiness

The manuscript is ready to submit when:

- [ ] Exact propagation results cover N = 2–6 with ≥ 20 disorder seeds
- [ ] n(N) plot has ≥ 5 data points with error bars from seed-level variability
- [ ] PyCCE benchmark completes for N = 2–6 at gCCE orders 2–4
- [ ] At least one multipartite entanglement measure implemented for N ≥ 3
- [ ] Schwartz et al. 2017 and related entanglement work cited with clear distinction
- [ ] Mesoscopic framing acknowledges prior usage and stakes out specific novelty
- [ ] Clustered solver convergence analysis (T₂ ratio vs. cluster size) complete
- [ ] At least one experimentally characterized bath geometry simulated
- [ ] Physical units on all quantitative figures
- [ ] Secular approximation explicitly justified
- [ ] All new results integrated into manuscript text and figures
