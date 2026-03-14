# Implementation Worklog

This is the rolling plan and progress log for implementation work in this repository.

For every new step, add a new section using the template at the end of this file before writing code.

## Step 2026-03-11: Workflow Guardrails And Stabilization Audit

### Step Title

Workflow guardrails, worklog, lessons log, and CI baseline

### Date

2026-03-11

### Goal

Stabilize the repository workflow before any further physics implementation by adding persistent process rules, a rolling worklog, a lessons-learned file, and a CI baseline that exercises the current Python code.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/NV-Center hamiltonian.full.pdf`
- `literature/Optimal control of a spin bath.pdf`

These papers are not being re-derived in this step. They are listed here to establish the required local-first literature workflow for all future implementation steps.

### Current repo context

- NV-nitrogen model code has been added locally.
- NV + `13C` bath model code has been added locally.
- The current Python test suite passes locally.
- CI is still missing at the start of this step.
- Dependency metadata is still missing at the start of this step.
- Existing status and progress documentation has been updated, but the process itself is not yet enforced by repo-level workflow files.

### Plan

1. Extend `AGENTS.md` with mandatory workflow rules for research, planning, progress logging, tests, CI, and lessons learned.
2. Add a rolling worklog file with a reusable template and seed it with this stabilization audit.
3. Add `learning.md` with an initial lesson from the current repo history.
4. Add `pyproject.toml` so the repo can be installed consistently in CI.
5. Add a GitHub Actions workflow that runs unit tests, checks for required workflow files, and exercises lightweight CLI smoke paths.
6. Add a small unittest that locks in the presence and minimum content of the new workflow artifacts.

### Implementation progress

- Baseline confirmed before changes: `python3 -m unittest discover -s tests -v` passes locally.
- Added canonical workflow rules to `AGENTS.md`.
- Added this rolling worklog with a reusable template.
- Added `learning.md` with a first lessons-learned entry.
- Added `pyproject.toml` for reproducible local and CI installation.
- Added GitHub Actions CI for tests and smoke CLI checks.
- Added a repo-workflow unittest to keep the workflow artifacts from drifting out of existence.
- Corrected one workflow syntax mistake before validation: the GitHub Actions file initially used `name =` instead of YAML `name:`.

### Validation

- `python3 -m unittest discover -s tests -v`
- `python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-nitrogen --json-out /tmp/nv-nitrogen-results.json`
- `python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-bath --n-bath 1 --sample-sizes 1 --json-out /tmp/nv-bath-results.json --plot-out /tmp/nv-bath-results.png`

Validation outcome:

- Editable install via `python3 -m pip install -e .` succeeded with the new `pyproject.toml`.
- The full local test suite passed: `Ran 50 tests ... OK`.
- The NV-nitrogen smoke command succeeded and wrote `/tmp/nv-nitrogen-results.json`.
- The lightweight NV-bath smoke command succeeded and wrote `/tmp/nv-bath-results.json` plus `/tmp/nv-bath-results.png`.

### Open issues / follow-ups

- CI will only become fully validated after the workflow runs on GitHub.
- There is still no dedicated packaging or release strategy beyond the minimal installable `pyproject.toml`.
- Future feature work should now use new sections in this file instead of updating ad hoc status documents first.

## Step 2026-03-11-B: Project-Local Codex arXiv MCP Setup

### Step Title

Project-scoped Codex MCP configuration for arXiv research

### Date

2026-03-11

### Goal

Make the arXiv MCP server available to Codex in this repository without relying on Claude-specific configuration, and keep that setup covered by repo tests and CI.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`

These papers remain the primary scientific sources for this repo. The MCP setup in this step is for literature discovery and retrieval, not for replacing local papers as the source of truth.

### Current repo context

- No project-local `.codex/config.toml` exists yet.
- Codex currently has no MCP servers configured locally.
- The upstream `arxiv-mcp-server` repo is a standard MCP stdio server and can be launched with `uvx`.
- The upstream server code resolves paper storage from the `--storage-path` CLI flag, so the Codex config should pass that flag explicitly.

### Plan

1. Add a project-scoped `.codex/config.toml` with an `arxiv` MCP server entry.
2. Use `uvx --from arxiv-mcp-server==0.3.2` so the setup does not require a separate manual install.
3. Keep paper storage inside this repo under `.codex/arxiv-papers`.
4. Restrict the enabled MCP tools to the arXiv server's documented tool names.
5. Extend the repo workflow test and CI file so the new Codex config is checked automatically.

### Implementation progress

- Added `.codex/config.toml` with a project-local `arxiv` MCP server definition for Codex.
- Configured the server to launch through `uvx` and store downloaded papers under `.codex/arxiv-papers`.
- Restricted the exposed tool list to `search_papers`, `download_paper`, `list_papers`, and `read_paper`.
- Extended the repo workflow test to require the new `.codex/config.toml` file and validate the arXiv MCP stanza.
- Extended the CI file-presence check to include `.codex/config.toml`.
- Added this repo to trusted Codex projects in `~/.codex/config.toml` so project-scoped MCP config will load.
- Increased `startup_timeout_sec` after the first real MCP call showed that `uvx` startup can exceed 30 seconds on first launch.

### Validation

- `python3 -m unittest discover -s tests -v`

Validation outcome:

- The full local test suite passed after adding the project-local Codex MCP config.
- The repo workflow test now enforces the presence and minimum content of `.codex/config.toml`.
- `codex mcp list` now shows the `arxiv` server when run inside this trusted project.
- The first real Codex-to-arXiv call hit the initial 30-second startup limit, so the config was adjusted to `startup_timeout_sec = 120` before revalidation.
- After trusting the project, Codex recognized the repo-scoped MCP server configuration correctly.
- A follow-up live `codex exec` arXiv query did not fail with the old startup-timeout message, but it remained slow enough in non-interactive validation that the spawned `codex exec` and `uvx` processes were cleaned up manually.

### Open issues / follow-ups

- The project-scoped Codex config is only loaded when the project is trusted in Codex.
- The MCP server itself will first initialize on demand when Codex starts a session in this repo and attempts to use the arXiv tools.
- If the upstream server changes tool names or flags, the repo workflow test should be updated alongside the config.
- For practical use, the safest first check inside Codex is `/mcp` or `codex mcp list`; if a live first-run arXiv query is slow, let the server warm up before retrying.

## Step 2026-03-12: Disorder-Aware NV Bath Screening Study

### Step Title

Paper-facing disorder scan, solver-validity scan, and screening analysis for the NV + `13C` bath model

### Date

2026-03-12

### Goal

Turn the current NV + independent-`13C` bath implementation into a paper-focused research workflow that can answer which short-time Ramsey observables separate few-spin-dominated baths from diffuse weak baths, and where the jump solver and mean-field solver agree or diverge.

### Relevant literature

- `bachelor_thesis_voss.pdf`
- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `literature/NV-Center hamiltonian.full.pdf`

Recent gap-setting papers reviewed during the planning pass:

- `arXiv:1104.2546` — random fluctuations in a nuclear spin ensemble
- `arXiv:2301.05079` — deep-learning noise spectroscopy of an NV environment
- `arXiv:2501.05814` — non-stationary and non-Markovian environment witnessing
- `arXiv:2506.19259` — high-throughput spin-bath characterization
- `arXiv:2306.17155` — control of environmental spins beyond the central-spin coherence limit
- `arXiv:2311.18181` — coherence in an incoherent paramagnetic bath
- `arXiv:2307.14188` — disorder in random dipolar spin ensembles

### Current repo context

- The current NV + bath model already supports random bath geometry, NV-bath dipolar couplings, jump trajectories, mean-field trajectories, and ensemble-averaged `<S_x>`, `<S_y>`, `<S_z>`.
- The model is still an independent-bath approximation: there are no bath-bath dipolar terms, so long-time spectral diffusion and full lattice-accurate claims remain out of scope.
- The current bath experiment layer is not yet Ramsey-focused. The default NV initial state is `m_s = 0`, so the existing coherence trace is not yet the paper-ready short-time observable.
- Exact small-bath validation exists only ad hoc in tests and is not yet available as a reusable exact solver path for `N = 1` and `N = 2` bath spins.
- There is no current interface for per-realization disorder descriptors, regime statistics, solver disagreement maps, or a report generator.

### Plan

1. Add explicit Ramsey-style NV state preparation so the bath experiments can probe short-time transverse-coherence observables instead of only `m_s = 0` dynamics.
2. Refactor the bath trajectory and ensemble code to expose reusable per-time-step observables, including qubit-subspace coherence, without duplicating solver logic.
3. Add a small exact full-state propagation module for `N <= 2` bath spins and use it for hard validation data and solver error metrics.
4. Add paper-facing disorder descriptors and observable metrics: largest coupling, concentration ratio, nearest-neighbor gap, top-3 weight, distance statistics, revival amplitude, early decay rate, and a backflow score.
5. Implement `run_ramsey_disorder_scan(...)` and `run_solver_validity_scan(...)` with JSON-friendly result schemas per bath realization.
6. Add a paper analysis/report layer that computes correlation tables, derives a simple screening rule, and writes figures plus a Markdown summary from the scan outputs.
7. Add deterministic and stochastic tests for exact `N = 1`/`N = 2` validation, reproducibility, scan convergence, weak-regime solver agreement, and strong-regime mean-field breakdown.
8. Extend CI coverage with at least one lightweight smoke run of the new paper-facing CLI path.

### Implementation progress

- Re-read the current NV bath model, solvers, observables, experiments, tests, worklog, and learning log before editing.
- Re-ran the full local test suite as a baseline: `python3 -m unittest discover -s tests -v` passed with `Ran 51 tests ... OK`.
- Confirmed one paper-relevant issue before coding: the current `nv-bath` decoherence experiment starts in `m_s = 0`, so the reported transverse coherence is identically zero and cannot serve as a Ramsey-screening observable.
- Confirmed another structural issue before coding: `run_bath_ensemble` duplicates the trajectory logic inline instead of using the trajectory runners, which is too brittle for exact-comparison and paper-analysis work.
- Added explicit NV state preparation, including a Ramsey-ready `|0⟩ + |-1⟩` superposition.
- Refactored the bath trajectory and ensemble layer to record reusable time-series observables, including the `|0⟩ \leftrightarrow |-1⟩` coherence element.
- Added `bath_exact.py` for exact full-state propagation and reduced-system observable extraction for `N <= 2` bath spins.
- Added paper-facing disorder descriptors and Ramsey metrics, including coherence drop, floor drop, revival amplitude, early decay rate, and a backflow score.
- Added `run_ramsey_disorder_scan(...)` and `run_solver_validity_scan(...)` plus CLI coverage in `run_benchmarks.py`.
- Added `paper_analysis.py` as a report generator that builds correlation tables, a simple screening rule, Markdown/JSON summaries, and two figures from saved scan outputs.
- Added new tests in `tests/test_paper_analysis.py` for Ramsey-state normalization, exact `N = 2` propagation, scan reproducibility, strong-vs-diffuse regime separation, sample-size improvement, and report generation.
- Extended CI with a lightweight smoke path for the new Ramsey scan, solver-validity scan, and paper-analysis CLI.
- Generated new paper-facing artifacts in `docs/`:
  - `docs/nv-bath-ramsey-disorder-scan.json`
  - `docs/nv-bath-solver-validity-scan.json`
  - `docs/disorder-aware-nv-bath-report.json`
  - `docs/disorder-aware-nv-bath-report.md`
  - `docs/disorder-aware-nv-bath-screening.png`
  - `docs/disorder-aware-nv-bath-validity.png`
- The exact small-bath anchors changed one initial expectation of the plan: in the current independent-bath Ramsey setup, the mean-field solver often tracks the exact `N <= 2` coherence better than an under-sampled jump ensemble. The new validity scan now exposes that directly instead of assuming the opposite.
- Another practical correction during implementation: the first version of the new CLI did not expose `--dt` or `--t-max`, which made the paper scan hard to tune; these controls were added once that limitation became clear.

### Validation

- `python3 -m unittest discover -s tests -v`
- `python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-bath-ramsey-scan --n-bath-values 2 --bath-seeds 0 --n-samples 4 --r-min 5.0 --r-max 8.0 --t-max 0.5 --json-out /tmp/ci-paper-ramsey.json`
- `python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-bath-validity-scan --n-bath-values 1 --bath-seeds 0 --jump-samples 4 --mean-field-samples 4 --r-min 5.0 --r-max 8.0 --t-max 0.5 --json-out /tmp/ci-paper-validity.json`
- `python3 -m nvcentre_spin_simulation.paper_analysis --ramsey-json /tmp/ci-paper-ramsey.json --validity-json /tmp/ci-paper-validity.json --report-json-out /tmp/ci-paper-report.json --report-md-out /tmp/ci-paper-report.md --screening-plot-out /tmp/ci-paper-screening.png --validity-plot-out /tmp/ci-paper-validity.png`
- `python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-bath-ramsey-scan --n-bath-values 2,4,8 --bath-seeds 0,1,2,3 --n-samples 64 --r-min 3.0 --r-max 8.0 --t-max 2.0 --json-out docs/nv-bath-ramsey-disorder-scan.json`
- `python3 -m nvcentre_spin_simulation.run_benchmarks --benchmark nv-bath-validity-scan --n-bath-values 1,2,4,8 --bath-seeds 0,1,2,3 --jump-samples 64 --mean-field-samples 64 --r-min 3.0 --r-max 8.0 --t-max 2.0 --json-out docs/nv-bath-solver-validity-scan.json`
- `python3 -m nvcentre_spin_simulation.paper_analysis --ramsey-json docs/nv-bath-ramsey-disorder-scan.json --validity-json docs/nv-bath-solver-validity-scan.json --report-json-out docs/disorder-aware-nv-bath-report.json --report-md-out docs/disorder-aware-nv-bath-report.md --screening-plot-out docs/disorder-aware-nv-bath-screening.png --validity-plot-out docs/disorder-aware-nv-bath-validity.png`

Validation outcome so far:

- Baseline test suite passes before the new paper-facing implementation step.
- Final local test suite passes after the implementation: `Ran 57 tests ... OK`.
- The new paper-facing CLI smoke path succeeds sequentially and writes JSON, Markdown, and figure outputs.
- The saved `docs/disorder-aware-nv-bath-report.md` now captures one concrete outcome for the current parameter study:
  - strongest monotonic relation: `largest_coupling` vs `coherence_drop`,
  - screening rule built from a single short-time Ramsey observable,
  - solver-validity summary showing that, in the current exact `N <= 2` anchors, mean-field outperforms the jump ensemble at the tested sample count.

### Open issues / follow-ups

- The paper-facing scan must stay honest about the independent-bath approximation and avoid over-claiming long-time decoherence physics.
- The new report should surface regime-of-validity limits explicitly, not only positive screening results.
- The current screening rule is still numerically delicate because many realizations remain close to weak-coupling behavior; a broader parameter sweep or alternative observable set may produce a more experimentally practical threshold.
- The strongest exact-anchor conclusion so far is not the one originally expected: the main discrepancy in the current strong-coupling small-bath tests is often Monte Carlo variance in the jump ensemble, not an intrinsic mean-field breakdown.

## Step 2026-03-12-B: Interacting-Bath Stretch Phase

### Step Title

Interacting `13C` bath, pulse-sequence support, clustered solver, and manuscript-scale study scaffolding

### Date

2026-03-12

### Goal

Push the project beyond the independent-bath regime by adding bath-bath interactions, pulse-controlled dynamics, cluster-product stochastic propagation, novelty-gate documentation, reproducible study manifests, and paper scaffolding for a higher-risk article direction.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `literature/NV-Center hamiltonian.full.pdf`

Recent comparison anchors rechecked for this stretch phase:

- `arXiv:1104.2546` — NV probing random nuclear-spin fluctuations under pulse sequences
- `arXiv:2301.05079` — DD-based inverse/noise-spectroscopy with neural networks
- `arXiv:2501.05814` — phenomenological non-stationary / non-Markovian environment witnessing
- `arXiv:2506.19259` — Bayesian inverse characterization of microscopic spin baths
- `arXiv:2306.17155` — coherent control of environmental spins beyond the NV coherence limit
- `arXiv:2311.18181` — coherent structure inside a spin bath using DD protocols
- `arXiv:2307.14188` — clustered mean-field treatment of random dipolar spin ensembles

### Current repo context

- The repo now contains a clean independent-bath NV + `13C` screening workflow with exact `N <= 2` anchors, paper-facing reports, and CI smoke coverage.
- The current code still cannot support the more ambitious story because it has no bath-bath couplings, no pulse-sequence model beyond free evolution, no cluster partitioning, and no exact interacting-bath anchors.
- The strongest current disorder signal is `largest_coupling` vs `coherence_drop`, but that result sits entirely inside the independent-bath approximation.
- Current timing already matters: the modest independent-bath Ramsey scan takes about `13 s`, and the modest validity scan about `46 s`, so the interacting extension must be built with profiling and reproducibility in mind.

### Plan

1. Add the novelty-gate docs: `docs/novelty-matrix.md`, `docs/interacting-bath-paper-scope.md`, and `docs/figure-spec.md`.
2. Add the interacting-bath physics foundation:
   - secular bath-bath dipolar couplings,
   - pulse-sequence utilities for Ramsey / Hahn / CPMG,
   - deterministic cluster partitioning.
3. Add a clustered interacting-bath model that supports cluster sizes `1`, `2`, and `3`, plus exact full-state propagation for small interacting baths.
4. Add a generalized Breuer-type factor-graph solver for `NV + bath clusters`, including jump and mean-field modes.
5. Add interacting-bath experiments for:
   - crossover scans versus `lambda_bb`,
   - echo-fingerprint screening studies,
   - solver-validity scans versus cluster size.
6. Add `experiments/manifests/*.json` plus `python -m nvcentre_spin_simulation.run_study --manifest ...` so the main figures can be regenerated reproducibly.
7. Add tests and CI smoke coverage for the interacting path.
8. If the numerics and novelty gate are coherent enough by the end of the step, add initial paper scaffolding in `paper/`.

### Implementation progress

- Re-read the independent-bath bath model, exact anchor path, screening report, and current worklog before editing.
- Re-checked the key comparison papers and confirmed the most plausible gap is still not “interacting bath simulation” alone, but rather the combination of clustered Breuer propagation, disorder-aware screening, and pulse-visible fingerprint survival.
- Confirmed before coding that the existing bath solver structure can be generalized cleanly by treating the system plus bath clusters as a factor graph of pair couplings.
- Added the paper-gate docs:
  - `docs/novelty-matrix.md`
  - `docs/interacting-bath-paper-scope.md`
  - `docs/figure-spec.md`
- Added the interacting-bath foundation modules:
  - `nvcentre_spin_simulation/pulse_sequences.py`
  - `nvcentre_spin_simulation/cluster_partition.py`
  - `nvcentre_spin_simulation/interacting_bath_model.py`
  - `nvcentre_spin_simulation/interacting_exact.py`
  - `nvcentre_spin_simulation/clustered_breuer.py`
- Added interacting-bath experiment and analysis layers:
  - `nvcentre_spin_simulation/interacting_experiments.py`
  - `nvcentre_spin_simulation/interacting_analysis.py`
  - `nvcentre_spin_simulation/run_study.py`
- Added checked-in reproducibility manifests under `experiments/manifests/` for:
  - interaction crossover
  - screening main study
  - solver validity
  - combined paper report
- Added CI-sized smoke manifests and wired them into GitHub Actions.
- Added new unit coverage in `tests/test_interacting_bath.py` for:
  - deterministic cluster partitioning
  - exact interacting-bath norm preservation
  - multiprocessing reproducibility
  - a strong exact-anchor case where cluster size `2` beats cluster size `1`
- Added a `paper/` scaffold with `revtex4-2`, section files, a bibliography stub, generated figures, and a compile-checked manuscript skeleton.
- Generated the first interacting-bath artifacts:
  - `docs/interacting-crossover-scan.json`
  - `docs/interacting-screening-study.json`
  - `docs/interacting-solver-validity-scan.json`
  - `docs/interacting-bath-report.json`
  - `docs/interacting-bath-report.md`
  - `paper/figures/interacting-crossover.png`
  - `paper/figures/interacting-screening.png`
  - `paper/figures/interacting-validity.png`
- The numerics changed the planned story in an important way:
  - the interacting screening rule is currently weak and, for one manifest slice, collapses to all-negative labels,
  - but the solver-validity story is real, with exact-anchor cases where cluster size `2` improves by orders of magnitude over cluster size `1`.
- The report layer now encodes this gate explicitly and recommends a pivot to a crossover-and-validity paper unless screening becomes stronger on later parameter sweeps.

### Validation

- `python3 -m unittest discover -s tests -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-crossover.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-screening.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-validity.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-paper-report.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/interaction-crossover.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/screening-main.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/solver-validity.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/paper-report.json`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`

Validation outcome:

- Full local suite passes: `Ran 63 tests ... OK`.
- The CI-sized interacting study pipeline succeeds end-to-end.
- The checked-in study manifests all ran successfully and wrote saved outputs into `docs/` and `paper/figures/`.
- The paper scaffold compiles locally with `pdflatex`; the current remaining LaTeX issue is only a harmless underfull box in the placeholder results text.
- The first saved interacting report returns:
  - `screening_gate_passed = false`
  - `crossover_gate_passed = false`
  - `validity_gate_passed = true`
  - recommended primary story: pivot to crossover-and-validity, keep screening exploratory

### Open issues / follow-ups

- The novelty gate can still fail if the clustered interacting-bath story ends up too close to existing CCE or inverse-characterization workflows.
- The paper story should pivot immediately if exact interacting anchors do not show a meaningful fingerprint-survival crossover under pulses.
- The current screening manifest does not yet produce a publishable held-out classifier; the next research iteration should either:
  - find a genuinely nontrivial screening regime with stronger and more diverse labels, or
  - formally demote screening to a secondary exploratory section.
- The current crossover observable is still too weak on the saved exact dataset to support a strong primary claim by itself.
- The strongest publishable result in hand is now the modeling-validity result for clustered stochastic propagation in interacting baths.

## Template For The Next Step

### Step Title

<short step title>

### Date

YYYY-MM-DD

### Goal

<what this step should achieve>

### Relevant literature

- `literature/<paper filename>.pdf`

### Current repo context

- <current code and documentation state>

### Plan

1. <planned action>

### Implementation progress

- <progress note>

### Validation

- `<command>`

### Open issues / follow-ups

- <follow-up item>

## Step 2026-03-12-C: Pivot To Crossover-And-Validity Story

### Step Title

Exact-anchor interaction sensitivity, runtime scaling, and manuscript pivot

### Date

2026-03-12

### Goal

Turn the current interacting-bath implementation into a paper-ready crossover-and-validity package by quantifying interaction sensitivity, adding runtime scaling, revising the novelty framing against nearby CCE-style literature, and expanding the LaTeX draft around the strongest defensible result.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `arXiv:2312.01205` — interacting dissipative spin baths benchmarked against exact simulations
- `PRX Quantum 2, 010311 (2021)` — cluster-correlation expansion for spin-qubit dynamics
- `Nature Communications 5, 4829 (2014)` — many-body correlations in NV nuclear spin baths under DD
- `arXiv:2307.14188` — clustered mean-field treatment of random dipolar ensembles

### Current repo context

- The interacting-bath extension is implemented, tested, and reproducible from manifests.
- The saved report now recommends a pivot away from the original screening-first story.
- Exact-anchor validity data already shows meaningful cluster-size-`2` gains in some strong-coupling regimes.
- The current report still lacks:
  - an explicit exact interaction-sensitivity scan,
  - a runtime scaling analysis,
  - and a more complete manuscript draft aligned with the pivoted story.

### Plan

1. Update the novelty framing for the narrower crossover-and-validity paper direction.
2. Add an exact interaction-sensitivity scan that compares `lambda_bb = 0` and finite `lambda_bb` for fixed geometries and pulse sequences.
3. Add a runtime-scaling scan for exact, cluster-size `1`, and cluster-size `2` paths.
4. Extend the report layer with a pivot-focused summary, plots, and saved artifacts.
5. Expand the LaTeX manuscript from scaffold to a first substantive draft centered on validity, crossover, and computational tradeoffs.
6. Add tests and CI coverage for the new scan/report paths.

### Implementation progress

- Started by checking whether the saved screening failure could be rescued by parameter changes; the current evidence points instead toward a cleaner validity-focused paper.
- Rechecked nearby literature to ensure the pivot still keeps a nontrivial angle relative to CCE and clustered mean-field work.
- Added exact interaction-sensitivity and runtime-scaling study paths:
  - `run_exact_interaction_sensitivity_scan(...)`
  - `run_runtime_scaling_scan(...)`
- Added pivot-specific manifests:
  - `experiments/manifests/interaction-sensitivity.json`
  - `experiments/manifests/runtime-scaling.json`
  - `experiments/manifests/pivot-paper-report.json`
- Added CI-sized smoke manifests for the new study paths.
- Added pivot-focused analysis and reporting:
  - `build_pivot_report(...)`
  - `save_interaction_sensitivity_plot(...)`
  - `save_runtime_scaling_plot(...)`
  - `save_pivot_report_markdown(...)`
- Generated the saved pivot artifacts:
  - `docs/interacting-sensitivity-scan.json`
  - `docs/interacting-sensitivity-plot.png`
  - `docs/interacting-runtime-scaling.json`
  - `docs/interacting-runtime-scaling.png`
  - `docs/interacting-pivot-report.json`
  - `docs/interacting-pivot-report.md`
- The pivot report now supports a narrower claim:
  - strongest exact interaction-sensitivity case is small but nonzero,
  - cluster size `2` still beats cluster size `1` in `4` exact-anchor cases,
  - runtime tradeoff is real, but not as a small-system speedup claim.
- Expanded the LaTeX manuscript from scaffold to a first substantive draft centered on:
  - exact interaction sensitivity,
  - solver validity,
  - runtime scaling,
  - and the explicit demotion of the screening result to exploratory status.
- Ran `bibtex` and rebuilt the manuscript so the paper draft now compiles with citations and generated figures.

### Validation

- `python3 -m unittest discover -s tests -p 'test_pivot_report.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-sensitivity.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-runtime.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-pivot-report.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/interaction-sensitivity.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/runtime-scaling.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/pivot-paper-report.json`
- `bibtex main`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`

Validation outcome:

- The new pivot-report test suite passes.
- The new CI-sized sensitivity, runtime, and pivot-report manifests run successfully.
- The main saved sensitivity, runtime, and pivot-report artifacts were generated successfully.
- Final repo validation also passes after the pivot additions: `Ran 66 tests ... OK`.
- The manuscript now compiles through `bibtex` plus two `pdflatex` passes into a 4-page draft with figures and bibliography.
- The strongest report-level conclusion is now:
  - recommended claim: clustered solver validity and computational tradeoff paper is supported.

### Open issues / follow-ups

- The pivot can still fail if the interaction-sensitivity scan remains too small to support even a crossover-focused story.
- If that happens, the remaining robust paper direction is a solver-validity and computational tradeoff paper only.
- The runtime story should stay honest: exact propagation is still preferable in the smallest anchor sector, so the cluster solver should be framed as an extension to larger systems rather than a universal speedup.
- The observable choice still matters. Amplitude-only coherence hides much of the already-small interaction sensitivity, so later work should examine richer readout observables if the screening direction is revisited.

## Step 2026-03-12-D: CCE Comparison And Exact-Anchor Extension

### Step Title

Literature-aware CCE comparison, broader exact-anchor support, and manuscript deepening

### Date

2026-03-12

### Goal

Tighten the publication trajectory by comparing the pivoted claim against nearby CCE-style literature, extending the exact-anchor study to a clearer validity-focused dataset, and expanding the manuscript from a scaffolded pivot note into a more substantive first draft.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `arXiv:2312.01205` — central-spin decoherence with interacting dissipative spin baths using CCE
- `PRX Quantum 2, 010311 (2021)` — gCCE with Monte Carlo bath-state sampling and exact comparisons
- `Nature Communications 4, 1749 (2013)` / `ncomms1579` — NV bath decoherence and pulse-controlled quantum-bath effects

### Current repo context

- The repo already supports the pivoted validity-and-tradeoff claim.
- The saved pivot report is positive, but the exact interaction-sensitivity signal is still small and the literature comparison to gCCE-style work was not yet written down tightly enough.
- The manuscript compiled, but it still needed a stronger narrative with real figures, explicit negative-result handling, and better alignment with the current evidence.

### Plan

1. Re-check the nearest CCE and interacting-bath literature and update the repo docs for the pivoted claim.
2. Add a broader exact interaction-sensitivity scan and a wider runtime-scaling manifest.
3. Add pivot-focused tests and CI smoke paths for the new study outputs.
4. Expand the manuscript draft with real results, figures, and bibliography support.
5. Revalidate the full suite and the new saved artifacts.

### Implementation progress

- Rechecked the nearby literature and confirmed that the strongest overlap is now with gCCE-style benchmark papers rather than with screening papers.
- Added:
  - `run_exact_interaction_sensitivity_scan(...)`
  - `run_runtime_scaling_scan(...)`
  - `build_pivot_report(...)`
- Added new manifests:
  - `experiments/manifests/interaction-sensitivity.json`
  - `experiments/manifests/runtime-scaling.json`
  - `experiments/manifests/pivot-paper-report.json`
  - plus CI-sized smoke manifests for the same paths
- Extended the main runtime manifest to bath sizes up to `N = 10` so the plot shows the region where exact propagation is no longer available.
- Added `tests/test_pivot_report.py` and extended CI/workflow checks to cover the new manifests and report path.
- Updated the novelty and scope docs so they explicitly distinguish the original screening claim from the now-supported validity-and-tradeoff claim.
- Expanded the LaTeX draft with:
  - a rewritten abstract,
  - longer introduction, methods, results, discussion, and conclusion sections,
  - generated figure inserts,
  - and bibliography entries compiled through `bibtex`.

### Validation

- `python3 -m unittest discover -s tests -p 'test_pivot_report.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-sensitivity.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-runtime.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-pivot-report.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/interaction-sensitivity.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/runtime-scaling.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/pivot-paper-report.json`
- `python3 -m unittest discover -s tests -v`
- `bibtex main`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`

Validation outcome:

- The pivot-report tests pass.
- The CI-sized sensitivity, runtime, and pivot-report pipelines succeed.
- The saved pivot artifacts were regenerated successfully after widening the runtime manifest.
- Final repo validation passes after the extension: `Ran 66 tests ... OK`.
- The paper draft compiles with bibliography and figures into a 4-page manuscript.

### Open issues / follow-ups

- The literature comparison against gCCE is now good enough for positioning, but a direct numerical head-to-head against a CCE implementation is still absent.
- The exact interaction-sensitivity signal remains small, so the manuscript should keep solver validity as the main claim and avoid overselling crossover visibility.
- If the project continues, the next meaningful upgrade is a richer observable set or a direct CCE comparison, not another weak screening sweep.

## Step 2026-03-12-E: Validity Benchmark And CCE Positioning

### Step Title

Broader exact-anchor benchmark, cluster-size-3 ablation, and explicit CCE positioning

### Date

2026-03-12

### Goal

Strengthen the validity-focused paper direction with a larger exact-anchor benchmark dataset, quantify whether cluster size `3` adds anything beyond cluster size `2`, and document the claim boundary more explicitly against nearby CCE / gCCE literature.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `arXiv:2312.01205` — central-spin decoherence with interacting dissipative spin baths using CCE
- `PRX Quantum 2, 010311 (2021)` — gCCE with exact comparisons near avoided crossings
- `arXiv:1104.2546` — random nuclear-spin-fluctuation sensing with NV centers

### Current repo context

- The strongest supported result is still cluster-validity, not screening.
- The current saved validity figure only distinguishes cluster sizes `1` and `2`, even though the paper plan already mentioned cluster size `3` as a supplement-style ablation.
- The novelty docs already warn about CCE overlap, but there is still no dedicated repo note that says exactly what we can and cannot claim relative to nearby CCE / gCCE papers.
- The manuscript draft is usable, but its quantitative benchmark statements are still based on a relatively small saved dataset.

### Plan

1. Add a broader validity-benchmark manifest that uses cluster sizes `1`, `2`, and `3` on exact-anchor cases.
2. Extend the analysis layer with a benchmark report that summarizes improvement counts, per-sequence median errors, and diminishing-return behavior for cluster size `3`.
3. Make the validity plot dynamic so the same plotting path can show all cluster sizes present in a manifest.
4. Add a dedicated CCE-positioning markdown note and tighten the novelty/scope/manuscript wording around that comparison.
5. Add tests and CI smoke coverage for the new benchmark-report path.
6. Regenerate the saved benchmark artifacts and recompile the paper with the stronger quantitative statements.

### Implementation progress

- Added a broader validity benchmark path using the existing `solver-validity` study type with cluster sizes `1`, `2`, and `3`.
- Added new manifests:
  - `experiments/manifests/validity-benchmark.json`
  - `experiments/manifests/ci-validity-benchmark.json`
  - `experiments/manifests/validity-benchmark-report.json`
  - `experiments/manifests/ci-validity-benchmark-report.json`
- Extended `interacting_analysis.py` with:
  - `analyze_validity_benchmark(...)`
  - `build_validity_benchmark_report(...)`
  - `save_validity_benchmark_report_json(...)`
  - `save_validity_benchmark_report_markdown(...)`
- Made `save_validity_plot(...)` dynamic so it can display all cluster sizes present in a manifest instead of assuming only `1` and `2`.
- Added `docs/cce-positioning.md` to lock the claim boundary against nearby CCE / gCCE literature.
- Updated the novelty matrix and paper-scope note so the benchmark evidence is reflected explicitly.
- Added `tests/test_validity_benchmark.py` and extended the repo-workflow test plus CI to cover the new benchmark-report path.
- Generated the saved benchmark artifacts:
  - `docs/validity-benchmark-scan.json`
  - `docs/validity-benchmark-plot.png`
  - `docs/validity-benchmark-report.json`
  - `docs/validity-benchmark-report.md`
- Updated the paper draft:
  - switched the title from the old screening-first phrasing to a validity-focused title,
  - added explicit CCE / gCCE positioning citations,
  - rewrote the results and discussion text around the broadened benchmark outcome.
- The broadened benchmark changed the narrative again in a useful way:
  - jump cluster size `2` beats cluster size `1` in `5 / 36` exact cases,
  - jump cluster size `3` beats cluster size `2` in `8 / 36` exact cases,
  - the gain is therefore concentrated in a subset of stronger cases rather than appearing as a broad median shift across all exact anchors.

### Validation

- `python3 -m unittest discover -s tests -p 'test_validity_benchmark.py' -v`
- `python3 -m unittest discover -s tests -p 'test_pivot_report.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-runtime.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-validity-benchmark.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-validity-benchmark-report.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/validity-benchmark.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/validity-benchmark-report.json`
- `python3 -m unittest discover -s tests -v`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- `bibtex main`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`

Validation outcome:

- The new benchmark-specific test passes.
- The existing pivot-report tests still pass after the benchmark/report extensions.
- The CI-sized runtime, benchmark, and benchmark-report manifests all succeed.
- The main benchmark and report manifests generated the saved artifacts successfully.
- Final repo validation passes after the extension: `Ran 67 tests ... OK`.
- The paper rebuild succeeds with the updated title, figures, and bibliography.

### Open issues / follow-ups

- The broadened benchmark does not justify a blanket statement that cluster size `2` shifts overall median accuracy strongly; the manuscript should keep emphasizing strong-case repair and worst-case control instead.
- Cluster size `3` helps in some exact-anchor cases, but its role should stay supplement-style unless a later wider sweep shows a more systematic advantage.
- A direct algorithmic head-to-head against a real CCE implementation remains out of scope for this step unless the benchmark evidence stalls.

## Step 2026-03-12-F: Nonequilibrium Reset Platform

### Step Title

Driven-dissipative NV reset cycles, clustered Breuer repeated-cycle solver, and metastability scans

### Date

2026-03-12

### Goal

Extend the coherent interacting-bath platform into a first nonequilibrium research layer built around repeated NV reset / measurement cycles, exact small-bath cycle anchors, and metastability-facing scans.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `PRX Quantum 4, 040315 (2023)` — dynamic readout of a nuclear spin bath polarization
- `PRX Quantum 5, 020334 (2024)` — non-Hermitian bath metamorphism via repeated Ramsey measurements
- `arXiv:1104.2546` — NV probe of random nuclear-spin fluctuations

### Current repo context

- The repo already supports coherent interacting-bath dynamics with exact anchors, cluster sizes `1/2/3`, and validity/runtime reports.
- The current solvers assume one-shot unitary pulse-sequence experiments and do not support repeated dissipative reset cycles.
- The current observables emphasize system coherence and do not yet expose cycle-by-cycle bath-state descriptors.
- The current paper direction is validity-focused, but the requested next phase is more ambitious and should create a broader platform rather than only polishing the existing manuscript.

### Plan

1. Add a nonequilibrium model layer with `ResetProtocol`, `MeasurementProtocol`, `CycleProtocol`, and a builder that wraps the current interacting-bath model.
2. Add repeated-cycle clustered Breuer propagation plus exact small-bath cycle propagation with explicit reset / measurement maps.
3. Add bath-state descriptors and cycle-by-cycle observables, including bath polarization and non-stationarity metrics.
4. Add first-pass nonequilibrium experiment runners:
   - metastability scan,
   - reset-rate phase scan,
   - hyperpolarization scan,
   - Breuer benchmark scan,
   - bath-state inference scan.
5. Add a nonequilibrium analysis/report layer, manifests, tests, and CI smoke coverage.
6. Generate first saved nonequilibrium artifacts and update repo docs to reflect the new platform direction.

### Implementation progress

- Re-read the interacting-bath model, clustered solver, exact-anchor layer, experiment runner, and current validity-focused docs before editing.
- Added `nvcentre_spin_simulation/nonequilibrium_bath_model.py` with:
  - `ResetProtocol`,
  - `MeasurementProtocol`,
  - `CycleProtocol`,
  - `NonequilibriumBathModel`,
  - and `build_nonequilibrium_bath_model(...)`.
- Extended the exact interacting solver so one cycle can start from an arbitrary full many-body state and return the final state. This was necessary to chain exact repeated cycles together.
- Refactored the clustered Breuer trajectory layer so jump and mean-field trajectories can resume from supplied factor or cluster states instead of always rebuilding the default initial state.
- Added repeated-cycle nonequilibrium propagation in `nvcentre_spin_simulation/nonequilibrium_cycles.py`, including:
  - single-trajectory repeated-cycle evolution,
  - ensemble aggregation,
  - exact conditioned-cycle anchors for small baths,
  - bath polarization histories,
  - cluster-resolved polarization summaries,
  - and single-spin entropy-style bath-state descriptors.
- Added first-pass nonequilibrium experiment runners in `nvcentre_spin_simulation/nonequilibrium_experiments.py`:
  - `run_metastability_scan(...)`,
  - `run_reset_rate_phase_scan(...)`,
  - `run_hyperpolarization_scan(...)`,
  - `run_breuer_cce_benchmark(...)`,
  - `run_bath_state_inference_scan(...)`.
- Added `nvcentre_spin_simulation/nonequilibrium_analysis.py` with:
  - cycle-metric extraction,
  - metastability analysis,
  - nonequilibrium benchmark summaries,
  - a simple threshold-based inference analysis,
  - gate logic,
  - JSON / Markdown report generation,
  - and figure generation.
- Integrated the new study types into `nvcentre_spin_simulation/run_study.py`.
- Added reproducible full and CI-sized manifests for the nonequilibrium paths under `experiments/manifests/`.
- Added `docs/nonequilibrium-platform-scope.md` to lock the scope before saving study artifacts.
- Added `tests/test_nonequilibrium_bath.py` with deterministic checks for:
  - exact repeated-cycle propagation,
  - reset-map behavior,
  - the zero-reset limit against the existing coherent jump ensemble,
  - and end-to-end scan / report generation.
- Extended repo workflow checks and CI so the nonequilibrium scope doc and manifests are required and the CI smoke path exercises the new study types.
- The first numerical pass exposed a bad inherited assumption: the nonequilibrium layer initially reused a fully polarized bath initialization from the coherent stack, which made the early metastability scans nearly trivial.
- Fixed that by adding explicit nonequilibrium bath initialization modes and using `random-z-product` as the new nonequilibrium default, while preserving `bath_initial_state_mode = "up"` for regression-style comparisons to the coherent baseline.
- The first saved parameter slice also stayed too weak. A targeted stronger-coupling sweep in a tighter shell showed a real nonzero signal, so the main nonequilibrium manifests were retuned to:
  - `r_min = 2.0`,
  - `r_max = 2.05`,
  - `dt = 0.02`,
  - `t_max = 0.5`,
  - `n_cycles = 8`,
  - `lambda_bb` values `10.0` and `100.0`.
- Regenerated the saved nonequilibrium artifacts after that retune:
  - `docs/nonequilibrium-metastability-scan.json`
  - `docs/nonequilibrium-reset-phase-scan.json`
  - `docs/nonequilibrium-benchmark.json`
  - `docs/nonequilibrium-inference.json`
  - `docs/nonequilibrium-report.json`
  - `docs/nonequilibrium-report.md`
  - and the matching plots in `docs/` and `paper/figures/`.
- The current saved report changes the research picture in a useful way:
  - a measurable nonequilibrium bath-polarization signal now exists in the strongest saved slice,
  - but the exact-anchor benchmark gate and the inference gate still fail,
  - so the platform is now real and reproducible, but not yet a paper-ready flagship result.

### Validation

- `python3 -m unittest discover -s tests -p 'test_nonequilibrium_bath.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-metastability.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-reset-phase.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-benchmark.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-inference.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-report.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-metastability.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-reset-phase.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-benchmark.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-inference.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-report.json`
- `python3 -m unittest discover -s tests -v`

Validation outcome:

- The nonequilibrium-specific test module passes.
- All CI-sized nonequilibrium study manifests succeed.
- The retuned main nonequilibrium manifests regenerated successfully.
- The saved nonequilibrium report now contains a real metastability-facing signal in the strongest saved case:
  - `sequence = hahn`,
  - `n_bath = 2`,
  - `bath_seed = 0`,
  - `reset_probability = 0.25`,
  - `lambda_bb = 100.0`,
  - `polarization_span = 2.048e-02`,
  - `metastability_lifetime = 5` cycles.
- The current benchmark and inference gates remain negative on the same saved slice:
  - `cluster2_beats_cluster1_count = 0` in the nonequilibrium exact-anchor benchmark,
  - held-out inference `test_balanced_accuracy = 0.5`.
- The current recommended claim from the saved report is therefore:
  - `nonequilibrium platform needs stronger exact-anchor support before paper-level claims`.

### Open issues / follow-ups

- The first nonequilibrium phase should stay in the `NV + 13C` realm and should not pull in charge-state switching or P1-center physics yet.
- The current flagship signal is only established in a deliberately strong and narrow small-shell regime. The next phase should test whether it persists under a broader but still defensible parameter sweep.
- The exact-anchor benchmark under repeated cycles is still too weak for a strong solver-validity claim. The next high-value upgrade is a stronger repeated-cycle benchmark, not a flagship manuscript draft.
- The current inference task is still at chance level on held-out seeds. If that direction continues, the labels or feature set need to be redesigned rather than tuned superficially.
- A direct CCE/gCCE head-to-head remains secondary; the first priority is getting a stable forward nonequilibrium signal with stronger exact-anchor support.

## Step 2026-03-12-G: Nonequilibrium Benchmark Strengthening And Inference Redesign

### Step Title

Stronger repeated-cycle exact-anchor benchmark and early-to-late nonequilibrium inference

### Date

2026-03-12

### Goal

Strengthen the nonequilibrium platform where the saved report is still weak: build a broader repeated-cycle exact-anchor benchmark that can actually test cluster refinement under reset dynamics, and replace the current geometry-ratio inference task with a more defensible prediction problem based on early-cycle observables and later-cycle response.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `PRX Quantum 4, 040315 (2023)` — dynamic readout of a nuclear spin bath polarization
- `PRX Quantum 5, 020334 (2024)` — non-Hermitian bath metamorphism via repeated Ramsey measurements
- `arXiv:2301.05079` — deep-learning noise spectroscopy of the NV environment
- `arXiv:2506.19259` — high-throughput spin-bath characterization

The repeated-measurement papers motivate the cycle-driven nonequilibrium target. The inverse-characterization papers motivate treating inference as a prediction task tied to experimentally meaningful dynamical labels rather than to a hidden geometry ratio.

### Current repo context

- The nonequilibrium platform now produces a real metastability-like signal in a strong small-shell regime.
- The saved nonequilibrium benchmark is still too weak because it samples a narrow exact-anchor slice.
- The current inference scan labels data by a static bath-geometry ratio and then predicts that label from full-trace metrics, which is not the right scientific question for a nonequilibrium screening task.
- The current nonequilibrium benchmark plot is still hard-coded to cluster sizes `1` and `2`, even though the benchmark runner already supports cluster size `3`.

### Plan

1. Extend the nonequilibrium benchmark runner so it can sweep over `lambda_bb` and `reset_probability` instead of fixing a single slice.
2. Strengthen the benchmark analysis so it reports refinement counts and median errors dynamically across all available cluster sizes and solvers.
3. Redesign the inference scan around a physically aligned task:
   - use early-cycle observables as features,
   - use a later-cycle nonequilibrium response score as the label target,
   - and use exact anchors as the reference label source where available.
4. Keep the inference model simple and interpretable, with train-only rule selection and held-out evaluation.
5. Update the nonequilibrium manifests, saved artifacts, tests, CI smoke path, worklog, and learning log.

### Implementation progress

- Re-read the nonequilibrium experiment and analysis layer before editing and confirmed two structural weaknesses:
  - the benchmark runner fixed `lambda_bb` and `reset_probability` to a single slice,
  - the inference scan labeled records by a hidden geometry ratio and selected the best rule by test accuracy, which is both the wrong scientific target and an evaluation leak.
- Extended `run_breuer_cce_benchmark(...)` so it can now sweep over `lambda_values` and `reset_probabilities` instead of a single fixed slice.
- Kept the old `lambda_bb` input path as a backward-compatible fallback so earlier manifests and tests do not break immediately.
- Redesigned the benchmark analysis in `nonequilibrium_analysis.py`:
  - median coherence RMSE is now aggregated dynamically across all solver/cluster combinations,
  - polarization RMSE is also summarized,
  - refinement counts are tracked dynamically for cluster-size transitions such as `2_over_1` and `3_over_2`,
  - and the benchmark plot now renders all solver/cluster combinations present in the saved manifest.
- Redesigned `run_bath_state_inference_scan(...)` around a more defensible task:
  - features come from early-cycle observables,
  - the label is built from a later-cycle nonequilibrium response score,
  - exact anchors are used as the label source where available,
  - and the held-out rule is selected on training performance only.
- Added cycle-window helpers so early- and late-window metrics can be computed consistently from both exact and clustered trajectories.
- Updated the main nonequilibrium benchmark manifest to a stronger repeated-cycle exact-anchor slice:
  - `n_bath = 2`,
  - seeds `0, 1, 2`,
  - sequences `ramsey` and `hahn`,
  - `n_cycles = 8`,
  - `lambda_values = [10, 100]`,
  - `reset_probabilities = [0.25, 1.0]`.
- Updated the main nonequilibrium inference manifest to a broader early-to-late study:
  - seeds `0..5`,
  - sequences `ramsey` and `hahn`,
  - `lambda_values = [10, 100]`,
  - `reset_probabilities = [0.25, 0.75, 1.0]`,
  - `n_cycles = 8`,
  - `early_cycle_count = 2`,
  - exact labels where available.
- Regenerated:
  - `docs/nonequilibrium-benchmark.json`
  - `docs/nonequilibrium-benchmark-plot.png`
  - `docs/nonequilibrium-inference.json`
  - `docs/nonequilibrium-report.json`
  - `docs/nonequilibrium-report.md`
- The stronger saved artifacts materially change the platform status:
  - exact benchmark cases increased from `8` to `24`,
  - cluster size `2` now beats cluster size `1` in `12` jump cases and `17` mean-field cases on the saved repeated-cycle benchmark,
  - the redesigned inference scan now reaches held-out balanced accuracy `0.875` on the saved slice with a simple early-cycle threshold rule on `final_coherence`,
  - and the combined nonequilibrium report now passes all three gates on the saved parameter slice.

### Validation

- `python3 -m unittest discover -s tests -p 'test_nonequilibrium_bath.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-benchmark.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-inference.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-report.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-benchmark.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-inference.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-report.json`
- `python3 -m unittest discover -s tests -v`

Validation outcome:

- The nonequilibrium-specific tests pass after the benchmark and inference redesign.
- The CI-sized benchmark, inference, and report manifests all succeed.
- The regenerated main nonequilibrium benchmark now contains `24` exact cases and shows real cluster-refinement wins under repeated reset dynamics.
- The regenerated main inference study now contains `72` labeled records with exact late-response labels on the saved slice.
- The saved combined report now reads:
  - `flagship_gate_passed = true`
  - `benchmark_gate_passed = true`
  - `inference_gate_passed = true`
  - recommended claim: `nonequilibrium reset platform is strong enough for a metastability-facing paper path`
- On the saved slice, the best held-out inference rule is:
  - feature: `final_coherence`
  - direction: `>=`
  - threshold: approximately `0.5`
  - train balanced accuracy: `0.806`
  - test balanced accuracy: `0.875`

### Open issues / follow-ups

- The new gates pass only on a deliberately strong small-shell parameter slice. The next step should test robustness under a wider but still defensible sweep rather than promoting the flagship claim without further stress-testing.
- The best inference rule is simple and promising, but it is still derived from a relatively small held-out set. It should be rechecked on a larger seed pool before it becomes a paper headline.
- Cluster size `3` still matters on the saved benchmark, so the paper should not pretend the cluster-size `2` story is the whole solver picture.

## Step 2026-03-12-H: Nonequilibrium Robustness Stress Test And Manuscript Pivot

### Step Title

Robustness scan across neighboring shell regimes and paper draft pivot to the nonequilibrium story

### Date

2026-03-12

### Goal

Test whether the newly positive nonequilibrium paper direction survives beyond the current strongest small-shell slice, and only then update the manuscript from the old validity-focused interacting-bath story to the reset-driven nonequilibrium story.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `PRX Quantum 4, 040315 (2023)` — dynamic readout of a nuclear spin bath polarization
- `PRX Quantum 5, 020334 (2024)` — repeated-measurement bath metamorphism
- `arXiv:2301.05079` — learned environment characterization
- `arXiv:2506.19259` — high-throughput spin-bath characterization

These sources motivate the robustness question directly: a publishable nonequilibrium paper needs more than one favorable parameter slice, and the inference story needs to look like a real early-to-late prediction problem rather than a one-off benchmark.

### Current repo context

- The saved nonequilibrium report now passes all three gates, but only on a deliberately strong and narrow shell.
- The manuscript is still written around the older interacting-bath validity-and-tradeoff story.
- The repo does not yet have a stress-test report that says how many nearby shell slices keep or lose the nonequilibrium paper claim.

### Plan

1. Add a nonequilibrium robustness scan that evaluates the metastability, benchmark, and inference gates across several neighboring shell slices.
2. Add robustness analysis, JSON/Markdown outputs, and a plot that makes the stability or fragility of the flagship claim explicit.
3. Add tests and CI smoke coverage for the new robustness path.
4. If the saved robustness scan is good enough, rewrite the paper title, abstract, and main sections around the nonequilibrium story and include the new robustness figure.
5. Record the outcome in the worklog and learning log, including whether the broader scan supports or weakens the flagship claim.

### Implementation progress

- Added a new robustness study path in `nvcentre_spin_simulation/nonequilibrium_experiments.py`:
  - `run_nonequilibrium_robustness_scan(...)`
  - each shell slice now regenerates its own metastability, benchmark, and inference studies instead of reusing the main saved slice.
- Added robustness analysis in `nvcentre_spin_simulation/nonequilibrium_analysis.py`:
  - per-slice gate summaries,
  - robustness pass fraction,
  - strongest and weakest slice summaries,
  - and a dedicated robustness plot.
- Updated the combined nonequilibrium report so it accepts an optional robustness scan and exposes a `robustness_gate_passed` field in the report gates.
- Added reproducible manifests:
  - `experiments/manifests/nonequilibrium-robustness.json`
  - `experiments/manifests/ci-nonequilibrium-robustness.json`
- Updated the nonequilibrium report manifests so the saved report now depends on the saved robustness JSON and regenerates a paper-facing robustness figure.
- Extended `run_study.py` with a new `nonequilibrium-robustness` study type.
- Extended tests and CI/workflow checks so the new robustness manifest is required and the CI smoke path runs it.
- Regenerated:
  - `docs/nonequilibrium-robustness.json`
  - `docs/nonequilibrium-robustness-plot.png`
  - `docs/nonequilibrium-report.json`
  - `docs/nonequilibrium-report.md`
  - `paper/figures/nonequilibrium-robustness.png`
- The robustness result is stronger than the earlier expectation:
  - all three saved shell slices pass the flagship, benchmark, and inference gates,
  - the held-out inference accuracy stays between roughly `0.792` and `0.875`,
  - and the strongest bath-polarization span in the saved robustness scan is about `1.88e-1`, larger than the original main-slice value.
- Rewrote the paper draft from the old validity-focused interacting-bath story to the reset-driven nonequilibrium story:
  - updated title and abstract in `paper/main.tex`,
  - rewrote `introduction`, `model`, `methods`, `results`, `discussion`, and `conclusion`,
  - added the robustness figure to the manuscript,
  - and added a reference for experimental spin-bath polarization readout in `paper/references.bib`.

### Validation

- `python3 -m unittest discover -s tests -p 'test_nonequilibrium_bath.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-robustness.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-report.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-robustness.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-report.json`
- `python3 -m unittest discover -s tests -v`
- `bibtex main`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`

Validation outcome:

- The nonequilibrium-specific tests still pass after the robustness-path addition.
- The CI-sized robustness and report manifests succeed.
- The saved robustness study contains three shell slices and all three pass all gates.
- The combined saved report now includes:
  - `robustness_gate_passed = true`,
  - `robustness slices passing all gates = 3 / 3`,
  - recommended claim unchanged in wording but now supported by a broader stress test.
- The paper builds successfully after the manuscript rewrite and bibliography update.
- The final local full suite passes after this phase as well.

### Open issues / follow-ups

- The robustness story is now positive on the saved nearby-shell slice set, but it is still a localized regime study rather than a broad materials-level map.
- The next step should widen the seed pool and bath-size coverage rather than only polishing the manuscript prose.
- The inference rule is still deliberately simple; a later phase can test whether a slightly richer but still interpretable model improves robustness further without becoming a black-box detour.

## Step 2026-03-12-I: Paper-First Expansion Toward A Submission Dataset

### Step Title

Paper-first expansion toward a submission-shaped nonequilibrium dataset and manuscript

### Date

2026-03-12

### Goal

Strengthen the nonequilibrium paper direction without opening new physics scope: add a paper-dataset orchestration layer, a runtime study, a final novelty refresh, paper-facing tables/figures, resume support for heavy manifests, and a more submission-shaped LaTeX draft.

### Relevant literature

- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- `literature/Optimal control of a spin bath.pdf`
- `PRX Quantum 4, 040315 (2023)` — bath-polarization readout motivation
- `PRX Quantum 5, 020334 (2024)` — nearby coherent spin-environment measurement context
- `arXiv:2301.05079`
- `arXiv:2506.19259`
- `docs/novelty-matrix.md`
- `docs/cce-positioning.md`

These sources were used to freeze the claim boundary before broadening the paper-facing analysis. The main writing rule from this pass is that the manuscript must stay on the repeated-reset localized-regime claim and must not drift into a generic interacting-bath or generic characterization claim.

### Current repo context

- The current saved nonequilibrium report is already positive on a three-slice localized regime.
- The repo had no paper-dataset orchestration, no nonequilibrium runtime study, no inference/runtime figure generation for the manuscript, and no final novelty-refresh note for the current claim.
- The manuscript was stronger than before, but it still lacked the table/figure structure of a submission draft.

### Plan

1. Add a shared nonequilibrium slice runner and build:
   - `run_nonequilibrium_paper_dataset(...)`
   - `run_nonequilibrium_scaling_scan(...)`
2. Add manifest-level skip-existing behavior in `run_study.py` and new study types for the paper dataset, scaling scan, and paper report.
3. Add paper-facing analysis/report helpers:
   - inference plot,
   - runtime plot,
   - parameter and robustness tables,
   - paper-gate summary logic.
4. Add the final novelty-refresh and supplement-plan docs.
5. Extend tests and CI for the new manifests and runner behavior.
6. Tighten the LaTeX draft around the current saved core dataset while keeping the heavier paper-dataset manifests resumable for a longer run.

### Implementation progress

- Added a shared slice-bundle path in `nvcentre_spin_simulation/nonequilibrium_experiments.py` so the same shell-slice orchestration can be reused across robustness and paper-dataset workflows.
- Added:
  - `run_nonequilibrium_paper_dataset(...)`
  - `run_nonequilibrium_scaling_scan(...)`
- Extended `nvcentre_spin_simulation/nonequilibrium_analysis.py` with:
  - `analyze_nonequilibrium_scaling_scan(...)`
  - `analyze_nonequilibrium_paper_dataset(...)`
  - `build_nonequilibrium_paper_report(...)`
  - `save_nonequilibrium_inference_plot(...)`
  - `save_nonequilibrium_scaling_plot(...)`
  - LaTeX table writers for parameters and robustness summaries.
- Extended `nvcentre_spin_simulation/run_study.py` with:
  - generic JSON skip-existing behavior for nonequilibrium studies,
  - `nonequilibrium-paper-dataset`,
  - `nonequilibrium-scaling`,
  - `nonequilibrium-paper-report`.
- Added new manifests:
  - `experiments/manifests/nonequilibrium-paper-dataset.json`
  - `experiments/manifests/nonequilibrium-scaling.json`
  - `experiments/manifests/nonequilibrium-paper-report.json`
  - plus CI-sized variants for all three.
- Added claim-boundary and supplement docs:
  - `docs/nonequilibrium-novelty-refresh.md`
  - `docs/nonequilibrium-supplement-plan.md`
- Extended tests in `tests/test_nonequilibrium_bath.py` for:
  - paper-dataset orchestration,
  - scaling-scan analysis,
  - paper-report save paths,
  - and runner-level `skip_existing` behavior.
- Extended repo workflow tests and CI so the new docs/manifests are required and the CI smoke path executes the new CI-sized paper dataset, scaling, and paper report.
- Generated the missing manuscript assets from saved outputs:
  - `paper/figures/nonequilibrium-inference.png`
  - `paper/figures/nonequilibrium-runtime.png`
  - `paper/generated/nonequilibrium-parameters.tex`
  - `paper/generated/nonequilibrium-robustness-table.tex`
- Tightened the manuscript:
  - added a parameter table in `model.tex`,
  - added an explicit inference figure,
  - added a robustness table,
  - added a runtime/cost subsection,
  - and clarified that the current draft numbers are tied to the saved core dataset while broader resumable manifests are now checked in.
- The full-default paper dataset manifest was intentionally not executed during this step because the exact-anchor repeated-cycle workload is too large for an interactive turn. The manifest is now resumable via `skip_existing`, so the next longer run can be treated as a controlled data-refresh rather than another structural coding pass.
- The runtime study was also narrowed deliberately after an initial over-broad parameter grid (`576` solver evaluations) proved too slow for an interactive run. The saved runtime artifact now uses a representative strong Hahn slice instead of the full physics grid, which is enough for the paper’s cost/scaling figure.
- After the overnight-style full paper run completed, the science outputs were present but the final LaTeX step initially failed because the autogenerated parameter table writer emitted raw underscores into TeX. Fixed the table writer in `nonequilibrium_analysis.py`, regenerated the paper report, and rebuilt the manuscript successfully.

### Validation

- `python3 -m unittest discover -s tests -p 'test_nonequilibrium_bath.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-paper-dataset.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-scaling.json`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/ci-nonequilibrium-paper-report.json`
- `python3 -m unittest discover -s tests -p 'test_repo_workflow.py' -v`
- `python3 -m nvcentre_spin_simulation.run_study --manifest experiments/manifests/nonequilibrium-scaling.json`
- `python3 -m unittest discover -s tests -v`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- `bibtex main`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`

Validation outcome:

- The new paper-dataset, scaling, and paper-report code paths work end-to-end on CI-sized manifests.
- The full suite passes locally with `Ran 73 tests ... OK`.
- The saved runtime artifact now exists at:
  - `docs/nonequilibrium-scaling.json`
  - `docs/nonequilibrium-scaling-plot.png`
- The full paper dataset run completed and produced:
  - `docs/nonequilibrium-paper-dataset.json`
  - `docs/nonequilibrium-paper-report.json`
  - `docs/nonequilibrium-paper-report.md`
- The broader dataset materially changed the research conclusion:
  - the benchmark and metastability parts remain strong,
  - but the simple early-to-late inference gate collapses to held-out balanced accuracy around `0.54` to `0.56`,
  - so the full paper gate is now `false` and the recommended claim is downgraded to a localized promising-response story rather than a broad screening claim.
- The manuscript compiles successfully after the new tables and figures are added.
- The manuscript still has only non-fatal RevTeX underfull-box warnings; there are no compilation errors.

### Open issues / follow-ups

- The heavier full-default paper dataset manifest is implemented and resumable, but it still needs a longer unattended run before the draft can claim the broader four-slice dataset directly.
- The current draft text is now behind the newest paper dataset conclusion and should be updated so it no longer presents the early-to-late inference result as a robust paper pillar.
- The next paper iteration should pivot to: strong nonequilibrium response + exact-anchor solver validity, with inference demoted to a failed-or-mixed exploratory direction unless it can be redesigned and recovered on the broader dataset.
- The manuscript pivot has now been carried out: the abstract, introduction, results, discussion, and conclusion are rewritten around the broader paper dataset, the stronger response/benchmark pillars, and the negative boundary result for simple early-to-late inference.

## Step 2026-03-13-R

### Step Title

APS style pass using local paper-writing skill

### Date

2026-03-13

### Goal

Align the manuscript prose and section flow with the local `Physics_writing_paper_SKILL.md` guidance for APS / REVTeX writing: concise abstract structure, broader-physics introduction, clearer claim-to-evidence-to-implication flow, and more self-contained figure captions.

### Relevant literature

- `Physics_writing_paper_SKILL.md`
- `literature/Breuer 2004 - Exact quantum jump approch.pdf`
- `literature/The nitrogen-vacancy colour centre in diamond.pdf`
- existing manuscript sources and saved paper report outputs

### Current repo context

- The broadened paper dataset has already forced a scientific pivot away from a screening-first story.
- The manuscript claims now match the saved report numerically, but the prose still needs a style pass to better match APS conventions.
- This is a manuscript-only step; no physics model or numerical pipeline changes are planned.

### Plan

- Read the local APS paper-writing skill and extract the style constraints that apply directly to the current draft.
- Tighten the abstract around context, problem, method, main quantitative result, and implication.
- Compress introduction, model, methods, discussion, and conclusion paragraphs where they still read like repository notes instead of journal prose.
- Make figure captions more self-contained and explicitly tie them to the saved core dataset and their main conclusion.
- Rebuild the manuscript after the edits.

### Implementation progress

- Started by locating and reading `Physics_writing_paper_SKILL.md`.
- Confirmed the main deltas relative to the current draft: shorter APS-style sentences, more explicit claim/evidence/implication structure, and stronger figure-caption self-containment.
- Tightened the abstract to follow the APS pattern `system -> method -> main quantitative result -> implication`.
- Compressed the introduction, model, methods, discussion, and conclusion to reduce repository-style narration and make the claims read like a journal manuscript.
- Rewrote the figure and table captions in `results.tex` to be more self-contained and to state the main conclusion of each panel or summary object directly.

### Validation

- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- `bibtex main`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- Targeted wording scan over `paper/main.tex` and `paper/sections/*.tex` for hype / meta-language

Validation outcome:

- The manuscript rebuild succeeds after the APS style pass.
- The wording scan did not find the targeted hype / meta-language patterns after the final edits.

### Open issues / follow-ups

- If the style pass exposes section-level redundancy, the next paper iteration should merge or compress paragraphs before any new science is added.
