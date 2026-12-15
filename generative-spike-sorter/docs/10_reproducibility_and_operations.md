# 10 — Reproducibility, provenance and operations

## Define the reproducibility envelope

The contract is identical scientific arrays for repeated execution with the same input bytes, configuration, source revision, dependency/build versions, hardware/device, thread settings and deterministic implementation. Cross-version, cross-device and CPU/GPU agreement is a separate numerical validation problem. Fixed neural weights alone do not ensure repeatable computation.

PyTorch's documentation explicitly limits reproducibility across releases and platforms and describes deterministic-algorithm enforcement. The selected supported implementation target is **`torch==2.15.0`**, whose release record exists; it is **not installed or tested here**. Pin that optional backend with its Python/build/device profile and fail on an unsupported operation rather than silently accepting a nondeterministic path. Sources: [PyTorch 2.15 reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html) and [2.15.0 release record](https://pypi.org/project/torch/2.15.0/) (checked 12 December 2026).

## Initial process controls

The supplied `scripts/task.py` starts a child process with one numerical thread and `PYTHONHASHSEED=0`, selects the repository virtual environment if present, and puts `src/` on the module path. This controls the reference's process environment before NumPy/SciPy imports. It does not claim that every BLAS implementation or platform becomes bitwise identical.

The later PyTorch backend should set appropriate environment variables before initialization, request deterministic algorithms with errors enabled, disable algorithm benchmarking that depends on runtime measurements, set and record all RNG states, and use only tested dtype/kernel combinations. Verify the pinned backend's documented settings instead of copying obsolete CUDA flags. The default scientific oracle is CPU float64; mixed precision needs its own error and event-identity assessment.

Inference should not draw random samples in the default deterministic route. If a repeatable stochastic initializer is ever offered, label it separately, record its RNG algorithm/state and use deterministic kernels; a seed is not the whole configuration. Fixed finite restarts can avoid this requirement for the initial optimizer.

## Reproducible probabilistic-truth evaluation

Evaluation randomness is separate from inference randomness. A probabilistic reference can use a **fixed recorded bank of K=1000 surrogate truth draws** under the protocol in [06](06_validation_and_benchmarks.md) while the sorter remains deterministic. Record the truth-source version and hash, candidate-event ordering, `p_t` vector/hash, observation intervals, measurement-model assumptions, RNG implementation/version/state, sampled memberships (or the full recorded uniforms that determine them), and the draw-bank hash. A seed alone is insufficient to reconstruct draws across RNG/library changes. Use the same bank for every compared sorter and retain draw IDs in the result.

Save per-draw event/unit matches, TP/FP/FN and metrics. Label mean-of-metrics and metrics-of-mean-counts separately: nonlinear precision/recall/F1 generally do not commute with averaging. A pooled micro score aggregates counts within a draw before computing the score; a macro score averages eligible units within that draw. Record the zero-denominator and unmatched-unit rules. Increasing K reduces Monte Carlo noise only; it does not create new independently recorded neurons.

Separate Monte Carlo standard error, uncertainty about the reference labels/model, and uncertainty over animals/sessions. If draws treat candidate truth memberships as conditionally independent Bernoulli variables, report that assumption and sensitivity to burst/recording-correlated uncertainty. Use an independently recorded block/animal resampling schedule for population intervals, never spike-level resampling as a substitute for independent recordings. Evaluator-only truth files, draw banks and matching outputs are excluded from training, initialization, parameter selection and inference manifests.

## Stable ordering

Sort input files by explicit manifest order, not a filesystem enumeration accident. Sort channels by preserved IDs, groups by stable IDs and candidate ties by segment, sample, unit and proposal type. Give source-template and PCA basis signs deterministic conventions. Do not rely on arbitrary hash iteration or parallel task completion order.

Parallel jobs must read immutable inputs and write isolated outputs. Merge in a stable order. A deterministic sum may be slower than an atomic accumulation; correctness evidence comes first. Multi-GPU training is outside the initial repeatability contract.

## Hash the scientific content

Record SHA-256 for raw input files or a defined chunk/Merkle manifest, source version, normalized configuration, geometry, transforms, model weights if any and final scientific arrays. For large files, one full hash can be done at ingest; preserve the manifest and verify the source has not changed. File size/mtime alone is not a content hash.

Remote range reads need a manifest before a whole-file checksum is available: Dandiset version, immutable asset ID/path, series and electrode selection, source byte length, digest algorithm/scope, and verified fetched-block identities. Preserve provider digests faithfully; an S3 ETag or multipart digest is not automatically SHA-256. Cache keys include asset identity/digest and access context. Do not fetch an entire asset merely to claim a checksum for a ten-second review. Record partial integrity coverage honestly and reject a source change mid-run. [DANDI streaming](https://docs.dandiarchive.org/example-notebooks/tutorials/bcm_2024/analysis-demo/) and [PyNWB streaming](https://pynwb.readthedocs.io/en/stable/tutorials/advanced_io/streaming.html) establish the supported transport route; these identity/budget rules are project requirements.

Canonical array hashing includes key, dtype, shape, byte order and C-order bytes. Exclude runtime duration and wall-clock timestamps from the deterministic science hash, while retaining them in the run log. Container/archive byte equality is a separate transport property. Do not claim a whole report is byte-identical merely because event arrays agree.

The supplied reference logs source, input hashes, configuration, numerical versions and capability flags. P0 must extend this to a full lockfile and relevant CPU/BLAS/build information. Its provenance is a starting point, not a full reproducible environment image.

Canonical schema v2 uses segment-local `sample_index`. The reference's v1 global-storage coordinate is accepted only through an explicit legacy importer that retains input/output hashes, segment start offsets, and a physical-time equivalence check. The schema version belongs in science hashes, checkpoints, event sidecars, benchmark records, and model compatibility metadata. Equal integer values under different schemas are not equal event coordinates.

## Checkpoints and recovery

The production run directory contains immutable configuration and source manifest, append-only step history, versioned state checkpoints and a completion marker. Write a checkpoint to a new temporary file, validate its payload and checksum, then atomically rename within the same filesystem. A resumed run checks input/config/model hashes before accepting a checkpoint.

Store the best accepted state and the current search state separately. The checkpoint includes event/unit registry, template versions, motion knots, active overlap components, masks, objective version, iteration/restart position and RNG state when relevant. Restart from the last accepted state on numerical failure. Do not silently replay a checkpoint under new hyperparameters.

The reference CLI deliberately uses new output directories and exclusive file creation. It has no production resume implementation. An interrupted reference run can leave an incomplete directory; rerun to a fresh directory, retain the incomplete one if debugging, and never describe it as a valid completed result.

## Dependency and artifact management

Keep the minimal reference install separate from optional PyTorch, acquisition, NWB, remote-streaming, curation, comparison-sorter and simulation dependencies. `requirements-reference.txt` records the observed numerical environment; optional constraint files identify implementation targets, not a solved combined lock or evidence that those packages were run. Resolve and commit target-specific locks and record the Python build before comparing performance or determinism across machines.

SpikeInterface **0.106.0**, released 13 November 2026, is the adapter/comparison target. Its 0.105.3 release already contains Open Ephys fix #4883; pinning an older release can miss this timestamp/memory correction. [0.106.0 release](https://spikeinterface.readthedocs.io/en/latest/releases/0.106.0.html), [0.105.3 fix](https://spikeinterface.readthedocs.io/en/0.105.4/releases/0.105.3.html). A sorter wrapper does not bundle or validate the external sorter and its runtime. Run each baseline in a compatible locked environment/container, record the digest and resolved package versions, and perform a small format/clock/scale smoke test before a benchmark. Wrapper enumeration, successful import, and measured scientific performance are three different evidence levels. [Official sorter installation boundary](https://spikeinterface.readthedocs.io/en/latest/modules/sorters.html).

The requested DARTsort **0.5.35 / 22 November 2026** release could not be verified from an accessible version-specific primary record in this revision. The indexed [official PyPI project page](https://pypi.org/project/dartsort/) exposes 0.5.31, while [AIND's 20 November 2026 pipeline release](https://aind-ephys-pipeline.readthedocs.io/en/stable/releases/1.5.2.html) records its own DARTsort 0.5.34 dependency. These do not prove that 0.5.35 is absent. Treat 0.5.35 as an unresolved requested target, not a verified published/tested pin; confirm the exact PyPI artifact metadata and checksum before resolving that comparison profile. No DARTsort performance result is supplied.

Do not install model weights at module import. Optional models need a manifest with hash, source, supported input contract and training dataset references. Runtime is local and can operate offline after installation. Keep private recordings outside Git. Store small synthetic fixtures or fixture generators; reference public data by persistent ID, version, license and hash.

## Resource limits

Every fit has finite limits: candidate/unit/event counts, overlap component beam size, iterations/restarts, chunk samples, memory budget and optional wall time. Time-limited termination can be nondeterministic in how far it progresses; for strict result reproducibility, use operation/iteration limits and treat wall time as an outer abort that produces an incomplete status.

P1-03 local NCS/NWB readers enforce bounded slices immediately, before the later P4-03 session-robustness work. Optional DANDI/S3 readers also budget bytes fetched and disk cache use, verify range behavior, and fail instead of silently downloading an entire object. Their network integration tests apply only when enabled; offline mocked contract tests are permitted, and disabled remote access does not block Gate A. A local file read keeps source handles open only for the reader's documented lifetime and returns owned fitting buffers. Workers use independent handles; output code cannot overwrite raw input or shared cache entries. Short-read/timeout/cancel results are incomplete reads, not zero voltage or valid missing-spike evidence.

A limit hit must be recorded with affected interval/group and best accepted state. Native results expose `truncated`/`budget_exhausted`/`incomplete` flags as applicable. Never export a partial event train as if the entire requested recording had been processed.

## Observable diagnostics

Record accepted/rejected update counts, objective components, valid-observation counts, residual energy by channel/time band, template correlations, event rate, duplicate/refractory diagnostics, noise estimates, ambiguity counts, parameter-bound hits and identification warnings. Compare the residual with spike-triggered and artifact-triggered averages; a low global energy can hide structured missing spikes.

For the planned full-ring covariance and temporal AR model, also record the fitted channel map, regularization/eigenvalue floors, AR order/stability, training intervals, mask policy, and whitening/inverse-transform checks. Cross-group joint fits record proposed event correspondences, alternative separate-neuron explanations, held-out objective evidence and rejected merges. Shared-reference contamination and synchronous distinct units must remain visible in validation reports. Burst-CCG similarity alone cannot certify common neuronal identity. These diagnostics are planned production outputs; they are not silently attributed to the v1 reference solver.

Avoid automatic physiological conclusions from these metrics. Their purpose is to reveal model failure and guide review. Long recordings need time-stratified reports so brief drift or artifact periods are not averaged away.

## Release checklist

1. A fresh clone/extraction can install the declared environment and reproduce numerical checks.
2. No hidden truth or test labels reach the fit path.
3. Raw sources and clock/scale metadata survive ingestion unchanged.
4. Unsupported/missing metadata and incomplete results fail or report clearly.
5. Same-environment repeated processes have identical scientific arrays on the frozen fixture.
6. Cross-platform or GPU results use a separate documented tolerance study.
7. Release evidence distinguishes operator tests, independent simulation, real-unlabeled data and paired biological truth.
8. Export/cross-tool losses are explicit and recoverable from the canonical sidecars.
9. Gate A has a recorded human decision after P1-02, P1-03 early NCS/local-NWB readers, and review of a permission-cleared, actual ten-second Neuralynx NCS clip; passing synthetic/NWB fixtures alone does not close it. A disabled optional DANDI adapter does not block this gate.
10. Gate B has a recorded human decision after P2-03 joint refinement; covariance, timing-curvature, overlap and cross-group negative controls are included in the review packet.

This checklist is a scientific/software release gate, not evidence that the full release is already implemented in the starter.
