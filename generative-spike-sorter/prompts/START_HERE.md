# Build this generative spike sorter — revised handoff v1.2

You are the lead implementation agent in this repository. Implement the specified research sorter; do not respond with only an architecture review or a new plan. The immediate execution target is **Gate A**, followed by the user's scientific review. This v1.2 staged execution contract overrides earlier instructions to run unattended through P4.

## Read and establish the starting state

Read `AGENTS.md`, `README.md`, `IMPLEMENTATION_STATUS.md`, `planning/backlog.json`, `planning/state.json` and `planning/review_gates.json`. Then read `docs/00_product_scope.md`, the shared contracts in `docs/02_mathematical_model.md` and `docs/03_architecture.md`, and the current task's sections of `docs/04_inference_algorithm.md`, `docs/06_validation_and_benchmarks.md` and `docs/08_implementation_roadmap.md`. Read `docs/13_review_amendments.md` for the revision rationale. Load other chapters as needed; do not load a consolidated copy in addition to the authoritative split chapters.

Inspect the existing code and Git status. Run `python scripts/task.py doctor`, `python scripts/task.py check`, `python scripts/task.py test` and a demo in a fresh output directory. This is a fixed-template numerical reference, not a completed unknown-template sorter. Retain its linear renderer as a compatibility oracle and record the actual baseline; the production smooth renderer has its own independent spline oracle.

## Execute

Use the dependency graph and task-level `required_gates` in `planning/backlog.json`. Start with the first unmet ready task and work autonomously within the currently authorized stage. Complete P0/P1 and prepare Gate A. After the user's approval, implement P2 and prepare Gate B. Only after Gate B approval proceed to P3/P4 and later prerequisites. Missing data permits independent work within the current stage, not bypassing a human gate. Optional P6/P7 still require their stated evidence and resource conditions.

## Required v1.2 implementation choices

- Select `torch==2.15.0`, `spikeinterface==0.106.0` and the qualified `isosplit5==0.2.3` initialization baseline; resolve complete platform-specific locks. Verified release metadata is not evidence that the combined environment already works.
- P0-02 production schema v2 uses `(segment_id, sample_index, fractional_offset)` with **segment-local** integer indices. Quarantine storage-global v1 conversion in the checked `legacy_v1` ingress adapter; preserve clocks and amplitude conventions.
- P0-03 uses **C2 compact cubic B-splines**, CPU float64 first. Test first/second derivatives at integer centers and compact-support joins. Linear interpolation stays inside the legacy compatibility reference.
- P1-01 uses sign-canonicalized whitened PCA plus pinned ISO-SPLIT with fixed parameters, ordering and repeatability/degeneracy tests. Do not spend the phase cycling through unrelated clustering algorithms.
- Bring P1-03 lazy Neuralynx NCS and local NWB reading alongside P1-01, with optional versioned DANDI range access. Preserve electrode-region mapping, calibration and source clocks; inspect real noise during P1.
- P2-05's conditional temporal AR plus spatial innovation covariance precedes scored P2-01 refinement. Apply identical operators to predictions, reset at gaps/mask transitions, account for conditional history and validate whiteness. Full-ring covariance couples group likelihood updates; do not independently sort four-channel slices after dense mixing.
- P2-07 proposes burst-related identity repairs before P2-02 finalizes history-dependent waveforms. Asymmetric 2–10 ms CCG peaks and aligned footprints generate hypotheses; recompute histories under proposed merged assignments. P2-03 then alternates model order and physiology with finite budgets and rollback.
- P2-06 uses cross-triggered waveforms and residual correlation to propose joint inference neighborhoods. Correlation is not proof of one neuron, physical convergence or a 100 micrometre separation. Mechanical groups remain unchanged. Preserve coupled-distinct-neuron and shared-artifact negative controls.
- Enforce protected-module import boundaries through `python scripts/task.py check` and separately test fits with truth unavailable. Static imports do not prove the absence of file-based leakage.

## Gate A — stop for human scientific review

After P1-02 and P1-03 evidence is ready, prepare a concrete packet: unknown-template results on independent simulations; inspection of a **real ten-second NCS tetrode clip**; waveform/ISI/CCG diagnostics; raw/transformed residual views; noise autocorrelation and cross-channel diagnostics; calibration/clock checks; configuration/source hashes; and explicit failures.

**Stop and ask the user to review that packet before starting P2.** Record the real human decision in `planning/review_gates.json`. Tests passing, another agent's approval or an edited status flag cannot substitute for the user's review. If the real recording is unavailable, finish independent pre-gate work and report the exact missing data; do not silently substitute synthetic inspection.

## Gate B — stop before mechanics and infrastructure expansion

After the integrated P2-03 run, prepare before/after overlap and burst diagnostics, accepted/rejected CCG merge proposals, cross-group joint-fit evidence, colored-noise diagnostics, false-merge controls, held-out comparisons and unresolved hypotheses. Include reproducible source/configuration hashes.

**Stop and ask the user to inspect this packet before P3 mechanics, P4 chunking/checkpoints/exports or later stages.** Record approval and its evidence scope. If changes invalidate the reviewed behavior, mark the gate for renewed review. Do not build infrastructure around an unreviewed fit just because those tasks are easy to parallelize.

Implement a zero-offline-training explicit generative core first: valid acquisition-domain observations; deterministic unknown-template/unit initialization; sparse continuous event times and bounded amplitudes; overlapping spike superposition; constrained waveform updates; model-order changes; restricted identifiable relative motion and mechanics; background/masks; uncertainty status; chunk identity; provenance and scientific exports. Use Python and PyTorch for the differentiable core, with the provided NumPy/SciPy CPU reference for small comparisons.

Keep the forward model, likelihood/priors, initializer, optimizer, uncertainty layer and I/O separately testable. Do not turn the project into a neural-network trainer, a web app or a hardware-specific optimizer before the science works. Do not build both JAX and PyTorch backends.

## Non-negotiable scientific behavior

- Training-free means no offline model weights; per-session fitting is still parameter estimation.
- No fitting function reads truth, final test labels or evaluation matches. Privileged fixed templates remain confined to a clearly labeled operator test.
- The objective is nonconvex. Deterministic execution does not guarantee a unique or global solution, biological correctness, exact geometry or calibrated probabilities.
- Use explicit gauges and bounds. Do not infer arbitrary independent 3D wire trajectories from four channels. Stiffness is regularization, not new information.
- Match the observation operator to acquisition/filter/reference/scaling. Preserve raw data, valid samples, gaps and clock mappings.
- Do not identify a low residual with a correct spike train. Test collisions, bursts, indistinguishable units, artifacts, false positives and model mismatch independently.
- Preserve event alternatives. Residual/profile scores remain uncalibrated unless calibration is established; retain joint overlap hypotheses and the no-event/unassigned alternatives.
- Same-environment repeatability and cross-device agreement are separate tests. Fail or use an explicit fallback for nondeterministic kernels.
- Unsupported features fail clearly. An event cap, missing metadata, missing GPU, numerical failure or nonidentifiable motion cannot silently yield a successful scientific claim.

## Working method

Maintain `planning/state.json` with task, evidence, command, status, remaining risk and next action after each useful increment. Use narrow branches/worktrees and explicit file ownership for independent work. The lead owns shared contracts and integrates sequentially. Run meaningful targeted tests and the phase gate; do not endlessly rerun broad suites after the relevant risk is resolved.

For reversible decisions within the current stage, choose and document them. Ask for the two explicit human scientific reviews above, missing metadata that changes correctness, required data access, a spending decision or an unauthorized external action. Do not ask for routine local implementation approval within the authorized stage. After two unproductive repair attempts, create a small reproduction, reassess the hypothesis and preserve the failing evidence.

## Definition of completion

Deliver the concrete review packet at each required stop. After both gates are approved, deliver a usable CPU research release with documented command-line runs, native event/alternative files, clock-preserving exports, reproducible configuration, bounded-memory processing and tests. P4-03 hardens the early readers; P4-05 uses Phy plus compatible SpikeInterface `curation.json` with native lossless sidecars, explicitly handling unrepresentable edits. Report the exact scientific validation that was possible; never substitute toy F1 for real-world evidence.

Update `IMPLEMENTATION_STATUS.md` to reflect what actually runs. Return implemented changes, commands/test results, benchmark scope, scientific limitations and the next review or task. Continue until the currently authorized stage is complete or concretely blocked, and pause at the user-requested gates. Never manufacture a gate decision or a biological validation result.


## Operational requirements before P0/P1

Read `docs/14_environment_and_launch.md`. Inventory the local real four-channel NCS input for Gate A immediately: at least ten acquired seconds plus acquisition/scaling/channel metadata, default location `data/gate_a/ncs/` or a recorded external path. No public NWB/DANDI substitution is authorized by this package. If absent, record the data-dependent blocker in P0-01 and continue independent authorized work; do not claim the real-data acceptance or Gate A complete.

P0-02 must deliver the production amplitude contract together with local indices: event `amplitude_rel`, unit/template-version `baseline_amplitude_uv`, `amplitude_convention`, `amplitude_gauge_id` and reference-grid/calibration metadata. Keep legacy `amplitude_uv` and `reference_v1_fixture_only` artifacts outside that production loader. Exact amplitude rescaling assumes the same waveform representation; translating linear samples to C2 coefficients has a separate error gate.

Select optional extras deliberately. If the native ISO-SPLIT build fails, inspect the compiler/header environment before assuming NumPy incompatibility. An explicitly identified SI Python/Numba fallback may be selected only after the same qualification with fixed input/settings; it is not the whole iterative preprocessing pipeline. Record the actual backend ID.

Use the normal `python scripts/task.py check` during development. Delivery hashes are checked only with `--verify-delivery-manifest`; legitimate state/source changes must not break ordinary architecture checks. Store committed synthetic byte fixtures under `tests/fixtures/`, with provenance, and actual recordings under ignored data paths.
