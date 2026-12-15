# 03 — Architecture and module contracts

## Separation of responsibilities

The system has four independent components: a model that predicts voltage, an objective that scores predictions and priors, a search procedure that proposes and refines latent states, and a reporter that expresses what the data support. A neural initializer can replace one proposal component without replacing the objective or reporter.

```mermaid
flowchart TD
  A["Recording adapters"] --> B["Validated segments and transforms"]
  B --> C["Deterministic initializer"]
  B --> D["Voltage objective"]
  C --> E["Latent event and unit state"]
  E --> F["Forward operator and priors"]
  F --> D
  D --> G["Alternating refinement"]
  G --> E
  E --> H["Ambiguity and diagnostics"]
  H --> I["Native result and exports"]
  J["Optional pretrained proposals"] --> E
```

## Repository layout

The present `src/gensort/` is a small reference. Introduce the following boundaries as their backlog tasks are implemented; this is a target module map, not a claim that all modules exist.

| Target module | Owns | Must not own |
|---|---|---|
| `contracts` | Schema types, units, shapes, bounds and version migration | Dataset-specific guessing |
| `io` | Lazy raw access, metadata, clock maps, adapters and masks | Filtering or sorting |
| `transforms` | Calibrated scaling, reference, filter operators, whitening | Silent mutation of raw data |
| `geometry` | Probe groups, coordinates, rigidity and known uncertainties | Unconstrained neuron identity decisions |
| `model` | Template/field bases, event renderer, background and burst state | Reading ground-truth labels |
| `objective` | Observation likelihood, priors, complexity and support accounting | Proposal heuristics or posterior marketing |
| `inference` | Initialization, coordinate schedule, births, splits, merges and rollback | Export-specific time rounding |
| `uncertainty` | Competing event hypotheses, approximate uncertainty, calibration metadata | Relabeling scores as probabilities |
| `streaming` | Chunk ownership, halo, checkpoint and unit stitching | A claim of causal real time |
| `evaluation` | Independent truth matching, error strata and confidence assessment | Feeding test labels back to fitting |
| `export` | Native files, NWB, SpikeInterface and curation sidecars | Destroying native alternatives |
| `amortized` | Optional encoder, training and out-of-distribution checks | Mandatory imports for the offline core |

Keep the small v1 reference under its original API. Production v2 uses segment-local sample indices only; the `legacy_v1` ingress adapter translates storage-global v1 events and validates source clocks. The adapter is outside protected inference imports. The PyTorch renderer uses compact C2 cubic B-splines from P0-03; linear interpolation is confined to the compatibility oracle. Compare smooth rendering to an independent spline oracle, not to an identical fractional value from the linear family.

## Canonical internal contracts

**Recording source.** `read(segment_id, start, stop, channel_ids)` returns a bounded array `[samples, channels]`, a validity mask of the same shape, and a clock description. `start:stop` is half-open and refers to a gap-free segment. There is no global sample index that implies missing samples were recorded. Channel IDs are stable external identifiers; array column indices are local positions.

**Voltage block.** Float values in microvolts, with explicit scale provenance. A Boolean observation mask indicates available samples. Index masked values before residual arithmetic; `NaN * 0` is still `NaN`. Noise scales are strictly positive. Internally processed data carry an `operator_id` so a template in a raw domain cannot accidentally be fit to a whitened trace.

**Template bank.** For the reference, `[units, support_samples, channels]`, odd support length and a declared center. For the extended core, low-rank basis coefficients and support metadata plus an evaluator produce the same local waveform. Zero-norm, nonfinite and unidentifiable template normalizations are rejected. Normalize scale with a fixed positive rule and carry amplitude units in the result. Preserve the observed waveform polarity: a whole-template sign flip is not a free gauge when event amplitudes must be nonnegative. PCA or low-rank basis signs may be canonicalized only with the corresponding coefficient sign changes. If coefficients are learned, update event amplitude consistently after scale renormalization.

**Event table.** Production schema v2 requires a stable `event_id`, a `segment_id`, a stable `unit_id`, segment-local integer `sample_index`, `fractional_offset` in `[-0.5, 0.5)`, derived acquisition-clock seconds, amplitude, proposal provenance and fit status. The canonical identity of an event is not its row number. Alternatives reference an event group; two overlapping spikes can belong to one joint hypothesis without forcing categorical exclusivity across all spikes.

**Motion state.** A knot schedule, low-dimensional coordinates with micrometer units, reference frame, group membership, gauge constraints and a mode (`fixed`, `rigid_relative`, `flexible_restricted`). The state reports whether its estimate is data-informed, prior-dominated, weakly identified or unavailable. No trajectory is emitted as a measured absolute wire position without external calibration.

**Objective evaluation.** A scalar total plus named contributions, observation count, valid-support summary and parameter/version identifiers. Values are comparable only on the same observations and fixed objective hyperparameters. Log likelihood includes normalization terms when noise parameters are estimated. Report effective degrees of freedom and model-selection bookkeeping separately.

**Inference result.** State, best accepted objective, trajectory of accepted steps, stopping reason, unresolved alternatives, dropped proposal counts and whether any search budget was exhausted. A finite optimization budget is normal; it is not convergence. An event cap must produce a visible truncation flag, never silent success.

These are interface contracts, not third-party API spellings. Implement them as small typed Python classes/dataclasses initially. Use protocols at the source/model boundaries rather than a large inheritance framework.

## Transform consistency

The ideal observation equation is evaluated in the acquisition domain. If numerical fitting uses a transform `P`, apply `P` to both the observed signal and model prediction and account for the transformed noise distribution. A high-pass projection discards information: its good fit cannot be described as broadband voltage validation.

Use a spike-band path for candidate detection, then verify accepted states against the declared observation model. For a practical first release, fitting a documented spike-band signal is acceptable, provided the result identifies that domain. Evaluate a broadband residual separately only when a broadband forward/background model is available; otherwise mark broadband reconstruction not evaluated. Never silently redefine "raw residual" to mean a filtered trace.

Whitening with missing channels needs special care. The covariance of observed channels is a submatrix of the original covariance; the corresponding precision is generally not a submatrix of the original precision. Either use a diagonal model at first or compute a valid mask-specific marginal. Do not whiten invented zero samples and then pretend the zeros were observations. Filters may require a mask dilation near gaps so their support never leaks missing values into an observed residual.

## Background and artifacts

Start with bounded per-channel baseline/slow splines and a modest noise model. Background capacity must not absorb the neural waveform space. Compare a background-only null and inspect its high-frequency energy. A broad unconstrained low-rank factorization is unsafe because it can explain synchronous spikes or ripple-associated activity as nuisance variation.

Represent saturation and known acquisition artifacts with masks and reason codes. An optional artifact basis needs its own support, training/calibration source and restrictions. Unknown transients remain unresolved residual; forcing every transient into a neuron or known artifact is a modeling error.

## Chunking and persistent identity

Read bounded core windows with sufficient left/right halo for waveform support, filters and active motion interpolation. Events are **owned by center time in the half-open core**. Halo events participate in fitting but are not emitted twice. Reject crossing a clock discontinuity; do not make an invalid gap into a large halo.

Maintain a session-level registry of unit IDs, template versions and lineage. Match units across neighboring cores by waveform, spatial support, continuity and objective evidence with an unassigned option. Never match by row position or template amplitude alone. Ambiguous identity continuity becomes a lineage hypothesis. A multi-segment recording may retain IDs only if evidence and metadata support it.

Chunk size invariance is an evaluated tolerance, not automatically bitwise equality. Different contexts can change model selection. Use frozen fixtures and compare events, boundary errors and diagnostics for several chunk/halo schedules.

## Memory and performance plan

At 30 kHz, a ten-second float32 block occupies `300000 * C * 4` bytes before masks, predictions and gradients: approximately 19.2 MB for 16 channels and 460.8 MB for 384 channels. A one-hour 384-channel int16 source is approximately 82.944 GB. These are arithmetic budgets, not measured application memory.

Keep raw sources memory-mapped or lazily streamed. Only physical channel support is rendered for each event. Avoid allocating `[all units, all recording samples, all channels]`. Maintain an event-to-local-window sparse incidence structure. Dense spatial whitening spreads a local prediction across a statistical domain; score the complete affected transformed residual or its algebraically equivalent conditional quadratic. Unit identities can remain group-local while the likelihood couples their updates. Parallelize only independent statistical domains, or use coordinated deterministic block updates against the shared residual; do not independently sort four-channel slices of densely mixed data.

Begin with direct local operations. Profile before adding FFT convolution, vectorized candidate banks, GPU kernels or low-rank factorizations. A large GPU does not justify materializing the full design matrix. Save CPU and accelerator time, peak RSS/VRAM, channel count, duration, dtype, candidate count and precision/recall with every performance result.

## Optional dependency boundaries

The reference needs only NumPy/SciPy. The differentiable core adds PyTorch. Readers/exporters may add SpikeInterface, Neo, ProbeInterface and PyNWB; simulation tools and pretrained encoders stay optional. Resolve versions against the actual installed environment, commit locks, run compatibility tests and record package/adapter versions in provenance. Do not prescribe an untested "latest" combination.

Normal sorting must work without network access after installation. Large raw files remain on the host. A report refers to their hashes/locations; it does not embed all raw bytes.

## v1.1 inference boundaries

P1 fixes the baseline to sign-canonicalized whitened PCA plus `isosplit5==0.2.3`, subject to deterministic repeated-process and degeneracy qualification. Do not substitute another clusterer without an ADR and the same frozen comparison. PCA sign conventions act on basis/coefficient pairs, not on observed waveform polarity.

P2-05 introduces a conditional temporal AR likelihood and shrinkage spatial innovation covariance. The fixed order is temporal AR then spatial whitening. Estimate preliminary proposal-noise transforms during P1; freeze and validate the likelihood parameters on declared data before using objective gains or curvature. Gaps and mask transitions reset conditional histories. A failed whiteness diagnostic disables iid-based posterior interpretation; an effective-sample-size scalar is not a general covariance replacement.

P2-06 generates cross-group joint-fit candidates, and P2-07 generates early burst-related identity candidates before P2-02 finalizes history-dependent waveforms. P2-03 jointly revisits histories, assignments and model order. Both proposal types need negative controls for distinct but coupled neurons. Acquisition groups and mechanical connectivity remain unchanged when an inference neighborhood joins two tetrodes.

`python scripts/task.py check` traces protected numerical-module imports and rejects direct/transitive reachability into evaluation, synthetic/truth or legacy ingress modules. It reports absent future modules rather than claiming they were checked. This static rule does not prove that no runtime file or injected object contains labels; restricted input manifests and truth-withheld fit tests remain necessary.
