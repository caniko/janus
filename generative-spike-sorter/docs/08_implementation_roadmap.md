# 08 — Implementation roadmap and release gates

## Use the backlog as an execution graph

`planning/backlog.json` contains task IDs, dependencies, deliverables and acceptance evidence. The phases below are scope boundaries, not calendar promises. Execution pauses at the user-requested Gate A and Gate B; phase numbers alone do not authorize a task. A task is complete when its artifacts exist and its acceptance evidence is recorded. Runtime, biological accuracy and training requirements are measured uncertainties; there is no justified fixed hours-to-universal-sorter estimate.

The initial bundle is a validated numerical starting point. Do not mark the entire first phase done because a demo runs. The reference already supplies additive rendering, continuous offset conventions, known-template event fitting, masks and prior helper functions. Automatic differentiation, unknown templates, motion, model selection, readers and probability calibration remain work.

## P0 — Establish a trustworthy numerical and data foundation

Inventory the environment and existing source; preserve the reference. Resolve a target-specific dependency lock without downloading datasets or large model weights. Implement production schema v2 with segment-local sample indices, domain labels and round-trip serialization; quarantine v1 storage-global events behind the checked legacy importer. Add the differentiable PyTorch renderer with CPU float64 and C2 compact cubic B-splines first. Linear interpolation remains compatibility-only. Select `torch==2.15.0` and resolve its actual platform wheel/transitive lock during P0.

**Gate:** finite-difference and automatic first/second derivatives agree on independent smooth-basis cases including integer sample centers and compact-support joins; the smooth renderer agrees with an independent spline oracle within justified tolerance; scale, time origin, mask and support tests pass; canonical gauge transforms preserve the predicted voltage. Checkpoint/replay metadata identifies the software and input hash. Unsupported or incomplete data fails clearly.

Suggested derivative tolerance: relative error `<=1e-5` and absolute `<=1e-7` for scaled float64 toy quantities, tightened or relaxed only with documented conditioning evidence. The legacy linear oracle has separate one-sided knot tests; the production cubic B-spline renderer must have continuous first and second derivatives across all interior knots and declared compact-support joins. These are engineering targets, not observed performance of an unimplemented backend.

## P1 — Discover units without supplied templates

Implement deterministic detection, snippet selection and sign-canonicalized whitened PCA followed by a qualified `isosplit5==0.2.3` wrapper. Freeze its parameters, stable ordering and fallback/failure behavior. P1-03 brings lazy NCS and local NWB input alongside P1-01; it adds optional versioned DANDI range access and preliminary colored-noise diagnostics. Persist candidate origins and rejected/uncertain candidates. Test with independent simulations and a real ten-second NCS clip. A separate known-template command remains useful as a controlled ablation. **Stop for Gate A human review after P1-02 and P1-03 evidence is ready.**

**Gate:** the fit entry point has no truth access; unknown unit count and templates are recovered on frozen easy fixtures with preregistered event/identity criteria. Repeating the same process environment yields identical scientific arrays. All-noise and indistinguishable-unit controls fail gracefully. Unit count is not hardcoded from fixture truth.

## P2 — Joint continuous-time inference

After Gate A approval, implement P2-05 temporal AR plus spatial innovation covariance before P2-01 objective-based overlap refinement. Add P2-07 early asymmetric CCG/footprint burst proposals before P2-02 waveform/history finalization, and P2-06 cross-tetrode joint-fit proposals. P2-03 alternates model order, candidate merged histories and bounded waveform variation, rather than assuming a once-split burst unit will repair itself. Maintain a real objective trace with fixed valid-observation accounting. The background/null model must not become an unlimited spike absorber. **Stop for Gate B human review after the integrated P2-03 evidence packet.**

**Gate:** difficult synthetic tests separate overlap errors, burst attenuation errors, timing errors, oversplits and merges. At least one independent simulator and one mismatched waveform family are used. Improvements over the P1 baseline must survive held-out comparisons; lower fitted residual alone does not pass. Topology changes preserve event/lineage provenance. Budget exhaustion is visible.

## P3 — Test identifiable motion and mechanics

Implement fixed-geometry versus rigid-relative motion comparisons first. Then add graph-based restricted flex only where metadata defines meaningful links and uncertainty. Separate motion smoothness, deformation stiffness and frame anchoring. Compare source/template changes with motion changes, and implement sensitivity/profile diagnostics.

**Gate:** fixed geometry is retained when flexible motion is unsupported. In deliberately ambiguous tetrode simulations, the code reports non-identifiability/prior dominance rather than false physical certainty. Recovery claims use relative states in an anchored frame and independent ground truth. An experimental flex branch may be rejected while the research phase is considered scientifically resolved; document the negative result.

## P4 — Deliver a usable CPU research release

Extend the early P1-03 readers in P4-03 to full-session robustness, multi-stream alignment and representative format versions. Build chunk ownership, checkpoint/resume and a session-level unit registry. Add joint alternative output and clearly typed uncertainty status. Export through supported formats while retaining native continuous-time and ambiguity sidecars. Validate the user's acquisition workflow on a small real recording before processing a complete linear-track/sleep session.

**Gate:** no event is silently duplicated or lost at chunk boundaries; no unrecorded time is synthesized; native output survives NWB/curation round trips with documented lossy fields. Reader tests include real metadata and byte fixtures. Run ground-truth comparisons, null controls, calibration diagnostics where probabilities are emitted, and a complete-session stress test. Release notes distinguish synthetic, real-unlabeled and biological-ground-truth evidence.

If biological paired data or a user's recording is not accessible, complete the implementation and report those specific gates as pending. Do not fabricate a pass. Output can be released as an engineering prototype without biological accuracy claims; it cannot be called a validated biological sorter.

## P5 — High-density probes and measured scaling

Profile the accepted CPU core. Introduce spatial candidate neighborhoods, low-rank waveforms and sparse local updates before custom GPU kernels. Preserve a deterministic path. Expand geometry adapters to fixed dense shanks and benchmark each supported probe family.

**Gate:** memory scales with bounded chunk/local support; no full-recording dense unit design matrix; measured throughput, accuracy and numerical discrepancies are reported together. CPU/GPU equivalence uses declared tolerances and event matching, not a false promise of cross-device bitwise equality. A fallback is explicit when deterministic accelerator kernels are unavailable.

## P6 — Optional amortized initialization

Only start after profiling identifies initialization/refinement as an important bottleneck and the explicit solver has useful independent accuracy. Freeze data splits by animal/session/probe family and simulation parameter regime. Train a variable-channel/permutation-aware proposal model. Keep the explicit forward operator fixed for the first experiment.

**Gate:** accuracy and calibration do not regress on untouched tests; the hybrid achieves a preregistered end-to-end speedup including fallback and I/O; unsupported inputs trigger the deterministic initializer. Training targets from the solver are pseudo-labels with known biases. Independent labels/simulations assess correctness. Model artifacts include hash, preprocessing contract, supported domains and training manifest.

## P7 — Separate research extensions

Learned forward physics and causal streaming are separate optional tracks. A learned forward model changes the prior/model family; it cannot be described as just a faster solver of the identical equation. Causal streaming needs causal preprocessing, a latency budget, future-information audits and long-run stability. Neither is a side effect of frozen network weights.

**Gate:** each extension has its own objective contract, independent benchmark and fallback. If it does not help, keep the simpler explicit offline system.

## Benchmark targets versus observed results

For new gates, preregister targets before running the final test partition. The easy fixed-template gate in `06_validation_and_benchmarks.md` proposes event F1 `>=0.98` at 0.2 ms. Additional targets can include median absolute timing error `<=0.2` samples and zero output events in a fixed noise-only control with its threshold specified. These are deliberately scoped examples; they are not biological guarantees or a universal sensitivity/specificity operating point. Unknown-template gates need their own frozen conditions and thresholds.

Calibration needs sufficient independent examples, reliability intervals and stratified evaluation. A global ECE threshold alone is insufficient; high confidence errors in collisions may be hidden by common easy spikes. Compare proper scores and conditional errors against simple baselines, not just a single summary statistic.

## Work allocation

One lead owns the objective and shared contracts. Suitable parallel tasks after contracts stabilize are independent acquisition adapters, evaluation, exports, documentation and pure performance experiments. Template discovery, event refinement and geometry estimation are tightly coupled; make each change in a separate branch and integrate sequentially with its regression evidence.

Do not introduce a new UI, Rust rewrite, distributed training service or mandatory GPU while the CPU scientific gates are unresolved. If profiling later justifies a compiled kernel, keep its interface small and compare it with the original reference.

## Review gate evidence and revised ordering

The default first execution target is Gate A, not P4. Its packet contains reader/clock/calibration verification, a real ten-second NCS clip with raw/filtered residual and noise autocorrelation views, independent unknown-template simulation metrics, waveform/ISI/CCG diagnostics, model limitations and exact configuration/source hashes. The user must inspect and approve the concrete packet. A missing recording is a specific data blocker, not evidence that the gate passed.

Gate B requires the integrated P2 report: overlap hypotheses, burst-CCG merge proposals and rejected merges, recomputed histories under merged assignments, false-merge controls for coupled distinct units, full-ring noise diagnostics, cross-group joint-fit candidates, and held-out comparisons. It must include before/after examples and unresolved alternatives. Stop before P3 mechanics or P4 infrastructure until the user approves that report.

`planning/backlog.json` carries task-level `required_gates`; `planning/review_gates.json` holds the evidence and human decision. Tests and agents cannot self-approve a gate. Source or model changes that invalidate the approved evidence require the lead to mark the gate for renewed review. Routine local implementation and tests within an approved stage remain autonomous.

The DAG uses P2-07 for early burst proposals so P2-02 can consume candidate merged histories without a cyclic dependency. P2-03 then finalizes the bounded joint alternation. P2-05 precedes scored P2 overlap work; preliminary P1 noise diagnostics remain available before Gate A. P2-06 enables statistical cross-tetrode use without changing mechanical groups. P4-03 is now the session-hardening follow-up to P1-03 rather than the first time real voltage enters the project.


## v1.2 pre-launch acceptance details

P0-01 inventories the actual local four-channel NCS Gate A source before reader work. If it is unavailable, record that blocker and continue independent work; public NWB data is not an implicit substitute. Resolve separately selected optional dependency profiles and native build tools using Chapter 14.

P0-02 establishes one production v2 contract containing both local timing and `amplitude_rel`/`baseline_amplitude_uv` with versioned gauge, template and reference-grid metadata. The coordinate-only legacy adapter is not completion of this task. P1-01 qualifies the native candidate or an explicitly recorded SI Python/Numba low-level alternative; a fallback must preserve the project feature transform and pass its own tests.
