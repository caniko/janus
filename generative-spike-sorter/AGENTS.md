# Instructions for the implementing coding agent

## Mission

Build the research spike sorter described here. Execute the dependency-ordered backlog; do not stop after rewriting the plan or rerunning the toy demo. The supplied reference kernel is an operator oracle for small fixtures, not a completed sorter.

Read `planning/review_gates.json`, `IMPLEMENTATION_STATUS.md`, `docs/00_product_scope.md`, `docs/02_mathematical_model.md`, `docs/03_architecture.md`, `docs/04_inference_algorithm.md`, `docs/06_validation_and_benchmarks.md` and `planning/backlog.json` before changing scientific behavior. Read other documents when their task becomes relevant. For routine work, use the on-disk state rather than reloading every file each turn.

## Scientific invariants

1. No fitting function may read ground truth, evaluation matches, or held-out test labels. Distinguish the fixed-template operator fixture from unknown-template sorting.
2. Keep the mathematical objective, numerical optimizer, initializer and reporting layers separately testable.
3. All continuous parameters have declared units, bounds and gauges. Four channels do not justify arbitrary 3D geometry inference. An informative prior does not make an unidentifiable parameter measured.
4. Never equate lower training residual with correct unit identity. Require independent truth tests, held-out voltage, null controls, stability and model-complexity checks.
5. Unknown, unsupported and uncalibrated states are explicit. Do not silently drop events, mask gaps with invented data or turn scores into probabilities.
6. Preserve raw files. Keep spike-band analysis separate from low-frequency/LFP/SWR analysis. Record every scale, reference, filter and clock transform.
7. Keep inference local and free of offline pretraining through the CPU research release. Optional versioned public-data ingress is allowed when enabled by the task, with bounded downloads and explicit provenance. No model or dataset download at import time; no telemetry or remote inference is needed by the sorter. Encoder training stays behind its later evidence gate.
8. Never claim global optimization, a unique physical reconstruction, universal probe support or real-time throughput from the supplied tests.

## Implementation choices

Use Python, NumPy/SciPy for the small reference and PyTorch for the differentiable scientific core. CPU float64 is the numerical oracle. Keep GPU code optional and compare it with CPU within explicit tolerances. Do not implement both JAX and PyTorch. Avoid a web service, database, distributed scheduler or new GUI until the CLI and scientific gates pass.

Use explicit contracts and typed boundary validation. Validate finite values on observed samples; masked values may be nonfinite but must be excluded before arithmetic. Preserve both integer sample location and fractional offset. Keep source segment/clock identity. No train/test leakage through templates, whitening, noise models, normalizers or motion correction.

Prefer deterministic stable sorting, fixed update order, deterministic tie-breaking, finite iteration budgets and restart schedules. A seed alone is insufficient. Unsupported deterministic kernels must fail clearly or use a documented deterministic fallback.

## Execution and collaboration

The lead agent owns the objective, shared contracts and integration branch. Delegate independent readers, metrics, export and documentation with explicit file ownership. Do not permit concurrent edits to the same module. Merge one branch at a time; run the affected tests before updating shared state. Consult the current provider's capabilities instead of inventing model names or routing prices.

After each completed task, record its evidence, command, environment, commit if available, remaining risk and next task in `planning/state.json`. Status values are `todo`, `in_progress`, `blocked`, `done`. Record blocked external-data checks separately; continue other authorized work. A benchmark passes only when observed results meet the preregistered gate. If two failed fixes do not change the failure, write a minimal reproduction and revise the hypothesis before trying again.

When choices are reversible, decide and document an ADR. Ask the user only for missing scientific metadata that would change interpretation, unavailable data access, a spending decision, or an external action not already authorized. Do not request permission for ordinary local implementation, tests, reviews or fixes within the currently approved stage. The user explicitly requires human Gate A after P1 and Gate B after the integrated P2 fit; prepare reviewable evidence and stop at those gates.

## Verification

Run `python scripts/task.py test` before and after touching the kernel. Use targeted tests for each task. Add tests for scientific invariants and discovered bugs; do not pad counts with implementation-shaped assertions. Run a broader suite only at an integration or release gate. Keep negative controls and held-out comparisons executable.

Record skips, missing dependencies and unexecuted hardware paths. Never replace a failed benchmark with a weaker threshold merely to pass. If a method fails, preserve the result and retain the simpler working model. Update `IMPLEMENTATION_STATUS.md` when a capability becomes real.

## Completion

Default first target is Gate A: unknown-template discovery plus real ten-second NCS inspection. After explicit user approval, implement P2 and stop at Gate B for overlap/burst/cross-group review. Only after that approval proceed toward P3/P4 CPU release and later prerequisites. P6/P7 remain conditional on demonstrated need and evidence. End with concrete changes, tests, evidence, remaining experimental limitations and exact commands. Preserve all progress on disk so a later agent can continue without reconstructing the conversation.

## Required v1.1 choices and boundaries

P0-02 production schema v2 must include BOTH segment-local sample indices and active event `amplitude_rel` with unit/template-version `baseline_amplitude_uv`, `amplitude_convention: relative_to_unit_baseline` and declared gauge/reference-grid metadata. The `amplitude_uv` field belongs only to the frozen legacy reference and its explicitly marked migration artifacts; coordinate-only migration cannot be promoted to production v2. V1 storage-global conversion is confined to `legacy_v1`. Use C2 compact cubic B-splines for the PyTorch renderer and independent smooth-basis derivative checks. The fixed NumPy linear reference stays compatibility-only. Initialization is whitened/sign-canonicalized PCA plus qualified pinned native ISO-SPLIT. A native build or qualification failure may select the explicitly identified SpikeInterface Python/Numba low-level alternative only after the same qualification; preserve the PCA/snippet transform, record settings/axes and never silently substitute the whole iterative pipeline. See Chapter 14.

Shared full-ring statistical covariance is permitted and can couple group updates. Mechanical groups, statistical domains and joint inference neighborhoods are separate objects. Cross-triggered averages or noise correlation propose joint fits; they never alone prove shared neurons or physical contact distance. Burst CCG proposals must be considered before waveform histories are finalized, with histories recomputed under each merged hypothesis.

Before probability/curvature interpretation, validate temporal AR plus spatial innovation residuals, support accounting, parameter conditioning and independent calibration. Scalar effective-sample-size corrections do not establish calibrated multivariate posteriors.

Protected numerical modules may not import evaluation, synthetic/truth or legacy-ingress modules directly or transitively. `python scripts/task.py check` enforces the static policy and reports absent future modules. Runtime truth isolation remains a separate test. Human approvals are recorded from the user's actual review; agents cannot self-approve either gate.


## v1.2 launch and delivery rules

Before launch, supply a real four-channel NCS source containing at least ten acquired seconds, with scaling/channel/clock metadata, under `data/gate_a/ncs/` or record an external path. Gate A has **no automatic public-NWB fallback**. P0-01 records a missing-data blocker immediately and continues independent authorized P0/P1 work; the data-dependent acceptance and Gate A remain blocked. A later explicit user decision can change the input policy with a named source and updated contract; an agent cannot make that substitution on its own.

Use the minimal reference environment or the separately selected extras described in Chapter 14. Runtime constraints do not automatically constrain isolated C++ build dependencies. Record the compiler and NumPy-compatible binding headers. A successful build or one repeatable cluster fixture does not complete P1-01 scientific qualification.

Commit only small synthetic reader fixtures under `tests/fixtures/`, with provenance and a generation description. Actual recordings remain in ignored `data/` or external mounts. Negative reader fixtures may contain invalid metadata; their dedicated tests own that validation.

`python scripts/task.py check` is the development check and tolerates delivery-manifest drift after legitimate edits. `python scripts/task.py check --verify-delivery-manifest` is an explicit delivery-snapshot integrity check. Do not refresh hashes merely to conceal an unexpected mismatch in an unopened release. Demo launches without `--output` already create unique timestamped directories; explicit output paths retain overwrite refusal.
