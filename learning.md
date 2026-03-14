# Learning Log

Record mistakes, false starts, broken assumptions, and the rule that should prevent the same mistake in later steps.

## Entry 2026-03-11

### Date

2026-03-11

### Step

Workflow guardrails and stabilization audit

### What went wrong

The implementation moved ahead from benchmark recovery into NV-centre and `13C` bath code before the repository had a mandatory planning workflow, a persistent progress log, or CI.

### Why it went wrong

The technical work was progressing, but the process constraints were only implicit in chat history and were not encoded in repo files that future sessions would read automatically.

### How it was fixed

Added explicit workflow rules to `AGENTS.md`, introduced `docs/implementation-worklog.md`, created this `learning.md`, and added a minimal installable `pyproject.toml` plus GitHub Actions CI.

### Rule for next time

Do not start a new implementation phase until the repo has a written plan entry for that phase, a place to record progress, tests for the step, and CI coverage for the relevant code path.

## Entry 2026-03-11-B

### Date

2026-03-11

### Step

Workflow guardrails and stabilization audit

### What went wrong

The first draft of the GitHub Actions workflow used `name = "Python CI"` instead of valid YAML `name: "Python CI"`.

### Why it went wrong

The CI file was written quickly as a new config artifact and was not syntax-checked before the first validation pass.

### How it was fixed

Corrected the workflow header before running the validation commands and then validated the full install, test, and smoke-command path locally.

### Rule for next time

Treat new CI files like code: verify syntax-sensitive config carefully before running the first validation pass, and record the exact command set used to confirm the fix.

## Entry 2026-03-11-C

### Date

2026-03-11

### Step

Project-local Codex arXiv MCP setup

### What went wrong

The first real Codex call to the `arxiv` MCP server timed out at startup even though the server was registered correctly.

### Why it went wrong

The initial `uvx` launch had to resolve and prepare the upstream package, which took longer than the original 30-second MCP startup timeout.

### How it was fixed

Raised `startup_timeout_sec` in `.codex/config.toml` to 120 seconds and retried the validation after the project-local MCP setup was trusted and visible to Codex.

### Rule for next time

For MCP servers launched through `uvx`, assume first-run startup can be slow and set a generous `startup_timeout_sec` before using real tool calls as the validation step.

## Entry 2026-03-11-D

### Date

2026-03-11

### Step

Project-local Codex arXiv MCP setup

### What went wrong

Even after the startup timeout was increased, the non-interactive live `codex exec` validation path remained slow enough that it was not a clean proof of end-to-end arXiv query behavior.

### Why it went wrong

This validation path stacked several slow pieces together at once: Codex session startup, MCP server startup through `uvx`, and the first live arXiv query. That made it a poor first-line health check for a newly configured MCP server.

### How it was fixed

Used `codex mcp list` as the primary activation check once the project was trusted, documented the longer startup expectation, and cleaned up the hanging `codex exec` and `uvx` processes after the validation attempt.

### Rule for next time

Validate MCP integration in stages: first confirm the server is registered and visible, then test a real tool call separately, and clean up any background processes if the first live query stalls.

## Entry 2026-03-12

### Date

2026-03-12

### Step

Disorder-aware NV bath screening study

### What went wrong

The first version of the paper-facing bath CLI exposed the new scan benchmarks but did not expose `--dt` or `--t-max`, which made it impossible to tune the physically relevant short-time window from the command line.

### Why it went wrong

The experiment functions were designed with configurable time parameters, but the CLI work initially focused on wiring the new benchmark names and result files rather than checking whether the full scientific control surface was still reachable from the entry point users will actually run.

### How it was fixed

Added `--dt` and `--t-max` to `nvcentre_spin_simulation.run_benchmarks` and threaded them through the `nv-bath`, `nv-bath-ramsey-scan`, and `nv-bath-validity-scan` code paths before generating the final report artifacts.

### Rule for next time

For every new scientific experiment interface, confirm that the CLI exposes the parameters that determine the relevant physical regime before treating the interface as complete.

## Entry 2026-03-12-B

### Date

2026-03-12

### Step

Disorder-aware NV bath screening study

### What went wrong

The initial paper plan implicitly assumed that the main result of the solver-validity scan would be a clear mean-field breakdown in the strong-coupling small-bath regime.

### Why it went wrong

That assumption was based on the intended narrative of the project rather than on exact-anchor data from the current independent-bath Ramsey model. Once exact `N <= 2` propagation and seeded convergence checks were added, the stronger immediate effect was often Monte Carlo variance in the jump ensemble, while the mean-field path could stay closer to exact coherence for the tested observables.

### How it was fixed

Kept the solver-validity scan data-driven, updated the worklog to reflect the observed result, and adjusted the report wording so it describes the measured jump/mean-field correlation structure instead of forcing the original expectation.

### Rule for next time

Do not hard-code a scientific story into the analysis layer before exact-anchor checks exist; treat the first exact small-system results as a potential falsification of the planned narrative, not just as validation.

## Entry 2026-03-12-C

### Date

2026-03-12

### Step

Interacting-bath stretch phase

### What went wrong

The first combined interacting-bath report run was started before the main screening manifest had finished, so the report step failed with a missing-file error.

### Why it went wrong

The new manifest-driven workflow was treated as if the downstream report were independent, but the report manifest depends on the raw crossover, screening, and validity JSON outputs existing first.

### How it was fixed

Finished the raw study manifests first, then reran the paper-report manifest on top of the saved JSON files.

### Rule for next time

For manifest-driven research pipelines, make dependencies explicit and run the raw data manifests before the summary/report stage.

## Entry 2026-03-12-D

### Date

2026-03-12

### Step

Interacting-bath stretch phase

### What went wrong

The first interacting-bath report emitted undefined Spearman correlations because the exact crossover metric was constant on the saved dataset, and the initial screening manifest produced only negative labels.

### Why it went wrong

The initial high-risk story assumed that the exact crossover observable and the screening label would both show enough dynamic range on the first saved parameter slice. The data did not support that assumption.

### How it was fixed

Added explicit gate logic to the report layer:

- detect constant crossover data instead of reporting misleading correlations,
- count positive and negative screening labels directly,
- and recommend a pivot to a crossover-and-validity paper when the screening gate fails.

### Rule for next time

Treat novelty and publishability gates as numerical conditions, not just literature conditions; the report should surface when a planned storyline is not yet supported strongly enough by the saved data.

## Entry 2026-03-12-E

### Date

2026-03-12

### Step

Pivot to crossover-and-validity story

### What went wrong

The first interacting-bath analysis focused mainly on the magnitude of the coherence element, which suppressed most of the already-small interaction-driven signal.

### Why it went wrong

The magnitude is a convenient decoherence observable, but it removes phase information. In this project that made the crossover look more trivial than it really was.

### How it was fixed

Added an exact interaction-sensitivity scan that compares finite-`lambda_bb` traces to the `lambda_bb = 0` baseline using real and imaginary coherence components as well as the magnitude-based metrics.

### Rule for next time

Before concluding that a pulse-controlled signal is too weak, check whether the chosen observable has already averaged away the relevant structure.

## Entry 2026-03-12-F

### Date

2026-03-12

### Step

Pivot to crossover-and-validity story

### What went wrong

The initial runtime narrative implicitly leaned toward a speedup claim for the clustered solver.

### Why it went wrong

In the exact-anchor regime, exact propagation is still cheap enough that it can outperform the clustered stochastic solver at modest sample counts.

### How it was fixed

Reframed the runtime result as a computational tradeoff and applicability result: exact is best when it is still available, while the clustered solver remains usable beyond the exact cutoff and in stronger interacting cases where the cluster-size-`1` approximation fails.

### Rule for next time

Do not treat “extends to larger systems” and “runs faster on small systems” as the same claim; benchmark both explicitly before writing the paper narrative.

## Entry 2026-03-12-G

### Date

2026-03-12

### Step

Validity benchmark and CCE positioning

### What went wrong

The earlier, smaller exact-anchor dataset made the cluster-size-`2` improvement look more general than it actually is on a broader benchmark.

### Why it went wrong

The first validity-focused pivot was based on a limited number of exact cases. Once the benchmark was expanded to `36` exact-anchor Ramsey and Hahn cases with cluster size `3` added, the improvement pattern turned out to be concentrated in a subset of strong interacting cases rather than showing a broad median shift.

### How it was fixed

Added a broader benchmark manifest and report, regenerated the saved artifacts, and rewrote the manuscript/result summaries so they emphasize strong-case repair and worst-case control instead of a blanket median-improvement story.

### Rule for next time

Do not generalize a solver-validity claim from a narrow anchor set; expand the benchmark before turning a promising trend into the paper headline.

## Entry 2026-03-12-H

### Date

2026-03-12

### Step

Validity benchmark and CCE positioning

### What went wrong

The manuscript title was still written around the abandoned screening-first story even after the numerical evidence and report layer had already pivoted to a validity-focused claim.

### Why it went wrong

The paper scaffold evolved over several phases, and the title lagged behind the later report-driven claim changes.

### How it was fixed

Renamed the manuscript to a validity-and-tradeoff title and updated the abstract, results, discussion, and conclusion so the paper says exactly what the saved benchmark data supports.

### Rule for next time

Whenever a report gate changes the main claim, audit the manuscript title and abstract immediately rather than assuming the body text update is enough.

## Entry 2026-03-12-I

### Date

2026-03-12

### Step

Nonequilibrium reset platform

### What went wrong

The first nonequilibrium scans looked almost trivial because the new repeated-cycle layer inherited a fully polarized bath initialization from the earlier coherent bath code.

### Why it went wrong

That inherited initial state was acceptable for some earlier regression paths, but it is a bad default for a metastability-facing study because it leaves very little room for cycle-induced bath-state change.

### How it was fixed

Added an explicit `bath_initial_state_mode` to the nonequilibrium model builder, introduced `random-z-product` as the new nonequilibrium default, kept the old `up` initialization only for regression checks, and regenerated the saved nonequilibrium artifacts with the corrected default.

### Rule for next time

When reusing a coherent solver stack for nonequilibrium research, audit the inherited initial-state assumptions before judging whether a new effect is physically absent.

## Entry 2026-03-12-J

### Date

2026-03-12

### Step

Nonequilibrium reset platform

### What went wrong

The first saved nonequilibrium manifest slice was too weak to reveal a convincing cycle-dependent signal, which made the flagship direction look dead on first pass.

### Why it went wrong

The initial parameter slice stayed too close to the earlier moderate-coupling regime. That was a convenient first run, but it was not a strong enough test of the repeated-reset mechanism.

### How it was fixed

Ran a focused stronger-coupling parameter search in a tighter shell and retuned the saved nonequilibrium manifests to `r_min = 2.0`, `r_max = 2.05`, `dt = 0.02`, `t_max = 0.5`, `n_cycles = 8`, and `lambda_bb` values `10.0` and `100.0`, which produced a measurable bath-polarization span of about `2e-2` in the strongest saved Hahn case.

### Rule for next time

Do not declare a high-risk direction unpromising from a convenience parameter slice; perform at least one focused regime search before closing the gate.

## Entry 2026-03-12-K

### Date

2026-03-12

### Step

Nonequilibrium benchmark strengthening and inference redesign

### What went wrong

The first nonequilibrium inference task tried to predict a hidden geometry ratio from full-trace metrics and then chose the winning rule by held-out test accuracy.

### Why it went wrong

That setup mixed together two different mistakes:

- the label was not aligned with the actual scientific question of early-to-late nonequilibrium prediction,
- and the rule-selection logic leaked information from the test split into model choice.

### How it was fixed

Redefined the task so early-cycle observables predict a later-cycle response score, used exact anchors as the label source where available, and switched rule selection to training performance only before reporting held-out accuracy.

### Rule for next time

For any research-facing inference task, define the label from the scientific question first and keep model selection strictly separated from held-out evaluation.

## Entry 2026-03-12-L

### Date

2026-03-12

### Step

Nonequilibrium benchmark strengthening and inference redesign

### What went wrong

The first nonequilibrium benchmark slice was too narrow to say much about cluster refinement under repeated reset dynamics.

### Why it went wrong

It fixed too many control parameters at once, so the report mostly reflected one convenient benchmark slice rather than the repeated-cycle regime map we actually needed.

### How it was fixed

Extended the benchmark runner to sweep over `lambda_bb` and `reset_probability`, widened the saved exact-anchor slice, and regenerated the artifacts on a stronger repeated-cycle dataset where refinement counts can be measured meaningfully.

### Rule for next time

If a solver-validity statement depends on interacting nonequilibrium structure, vary the control parameters that generate that structure instead of benchmarking only one convenient slice.

## Entry 2026-03-12-M

### Date

2026-03-12

### Step

Nonequilibrium robustness stress test and manuscript pivot

### What went wrong

After the first positive nonequilibrium report, the manuscript could easily have been rewritten immediately around the strong main slice without any broader stress test.

### Why it went wrong

The project had just recovered from several earlier narrative pivots, so there was a temptation to treat the first all-green report as enough evidence for the paper storyline.

### How it was fixed

Added an explicit robustness scan across neighboring shell slices and only pivoted the manuscript after the saved robustness report showed `3 / 3` slices passing the full gate set.

### Rule for next time

Do not let the first positive research slice drive the paper draft by itself; require at least one nearby-slice robustness check before rewriting the manuscript around a new flagship claim.

## Entry 2026-03-12-N

### Date

2026-03-12

### Step

Nonequilibrium robustness stress test and manuscript pivot

### What went wrong

The initial intuition was that the first tight strong shell would remain the best or only convincing nonequilibrium regime.

### Why it went wrong

That intuition was anchored too strongly to the first successful saved slice rather than to a broader stress-test result.

### How it was fixed

Ran a neighboring-shell robustness scan and found that the strongest saved slice actually shifted to the nearby-mid shell, while all three saved slices still passed the full gate set.

### Rule for next time

Once a high-risk effect appears in one slice, test nearby slices before treating the original one as the canonical regime.

## Entry 2026-03-12-O

### Date

2026-03-12

### Step

Paper-first expansion toward a submission dataset

### What went wrong

The first runtime-study manifest was designed like a physics sweep instead of like a cost study, which made it far too slow for an interactive validation pass.

### Why it went wrong

The runtime figure was initially given the same parameter-grid mindset as the evidence-generation scans: multiple seeds, both sequences, multiple interaction values, and multiple reset probabilities. That multiplies cost without adding much information about computational scaling itself.

### How it was fixed

Stopped the over-broad runtime run, narrowed the saved runtime manifest to one representative strong Hahn slice, kept bath-size and cluster-size variation as the actual scaling axes, and documented the full heavier paper-dataset sweep separately as a resumable manifest rather than forcing it into the interactive validation path.

### Rule for next time

For any runtime or cost figure, vary only the dimensions that are part of the cost claim; keep the physics slice representative but fixed instead of turning the runtime study into another full science sweep.

## Entry 2026-03-13-P

### Date

2026-03-13

### Step

Post-run paper output verification

### What went wrong

The overnight-style paper run finished the numerical studies, but the final LaTeX build failed because the autogenerated parameter table contained raw underscores such as `n_cycles`.

### Why it went wrong

The paper-report table writer treated report strings as plain text instead of TeX content and did not escape LaTeX-sensitive characters before writing the generated `.tex` file.

### How it was fixed

Added a small LaTeX-escaping helper in `nvcentre_spin_simulation/nonequilibrium_analysis.py`, regenerated the paper report and tables, and reran the paper build successfully.

### Rule for next time

Any code that generates `.tex` directly must escape LaTeX-sensitive characters before the first overnight run; do not assume report strings are safe TeX by default.

## Entry 2026-03-13-Q

### Date

2026-03-13

### Step

Broader paper-dataset interpretation and manuscript pivot

### What went wrong

The earlier draft still treated the simple early-to-late inference task as if it might remain a main paper pillar after the broadened overnight dataset finished.

### Why it went wrong

The smaller positive dataset created too much optimism about a screening-style claim, even though that claim had not yet been stress-tested on the full four-slice paper dataset.

### How it was fixed

Read the completed paper report first, accepted that the inference balanced accuracy fell to roughly `0.54` to `0.56` across the broadened core dataset, and rewrote the manuscript around the stronger supported claim: reset-driven nonequilibrium response plus exact-anchor clustered-solver validity, with inference demoted to a mixed boundary result.

### Rule for next time

When a broadened production dataset lands, refresh the paper claim from the saved report numbers before editing the manuscript; do not let the pre-run narrative survive by inertia.
