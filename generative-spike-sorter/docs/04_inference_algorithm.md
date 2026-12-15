# 04 — Deterministic inference and model selection

Status: revised target specification. The algorithms below, including cubic splines, PCA/ISO-SPLIT initialization, colored noise, and joint identity proposals, are planned capabilities. The v1 NumPy kernel remains the smaller supplied-template compatibility implementation.

## What is and is not guaranteed

The implementation finds a reproducible local solution of a declared objective under a declared initialization and search budget. Joint unknown spike times, templates, unit count, background and motion form a nonconvex model-selection problem. The algorithm cannot promise a unique or global solution. "Exact" applies only to specified subproblems and small exhaustive checks, never to the full sorter.

Use a staged solver with rollback. First establish fixed geometry and a restricted template family; increase flexibility only when a held-out criterion and independent truth assessment justify it. Keep the explicit zero-training initializer available after any neural acceleration is introduced.

## 1. Prepare observations

Validate source time segments, channel identities, gain/offset units, saturation, masks and immutable acquisition/mechanical group membership. Production events use schema v2 segment-local `sample_index` plus `fractional_offset`; storage-global v1 indices exist only inside the legacy adapter. Retain the immutable raw manifest. Estimate candidate-detection noise from a robust declared method and keep its estimate out of test labels. If fitting a noise covariance, include its normalization term, use a positive-definite shrinkage rule and impose finite bounds to prevent trivial noise inflation.

Create an acquisition-domain operator and a separate proposal transform. Freeze preprocessing choices for each comparison. Extend artifact masks to the support of any filter that touches them. A segment that is too short for the selected support returns a structured insufficient-data result.

P1 computes preliminary robust AR and shared-array innovation estimates for proposal whitening, using only training/development background samples and excluding spike/artifact neighborhoods. Bootstrap spike-exclusion masks with robust-scale extrema before whitening; allow one fixed mask/noise refinement after provisional redetection and record both passes. This avoids requiring a finished sorter to estimate its own initial noise. Record the results as proposal estimates; the P1 baseline likelihood retains its stated scope. P2-05 qualifies and freezes the full AR-plus-innovation likelihood before P2-01 event refinement. Its order is fixed: physical-coordinate observation/prediction, complete fixed observation/preprocessing transform including any independent fitting-coordinate reduction, causal coordinate-specific AR innovation filter, then spatial Cholesky whitening. With no reduction these are per-channel AR filters. Reduce an exact common-reference null space before applying unequal AR filters; otherwise its fixed subspace may no longer be valid. Record the fitting-coordinate IDs separately from physical channels, propagate masks through the fixed coordinate map, and transform the total prediction identically. Reset on each gap-free interval and after mask interruptions, account for common conditional prefixes and covariance log determinants, and test autocorrelation and cross-lag residuals as specified in `02_mathematical_model.md`.

Full-array/ring noise sharing is the default wherever synchronized observations and support permit it. Covariance cross terms couple likelihood updates across tetrodes; immutable mechanical groups do not authorize independent sorting of densely whitened slices. Proposals may remain physically local, but accepted changes must be scored against the complete affected statistical residual. Report a justified covariance approximation when full-array support is inadequate.

## 2. Initialize without offline training

Detect positive/negative local extrema in the proposal signal with a stable channel/time tie-break. Consolidate only near-duplicate multichannel detections; do not globally suppress temporally overlapping spikes from distinct neurons. Save detections not currently assigned to a unit.

### Fixed P1 baseline: whitened PCA and qualified ISO-SPLIT

Choose one proposed baseline rather than leaving the clustering family to an implementing agent: robust noise whitening, deterministic PCA with canonical signs, and `isosplit5==0.2.3` from the author's Python wrapper [S11–S12]. Pin the source archive SHA-256 to `583cbb38711363a3d68a0a9ca616917fd2dca7c40978e901ae1168f679d045c2`, lock its build toolchain and numeric dependencies, and record the built artifact hash. This is a package choice awaiting qualification, not evidence that it is installed or deterministic here. Do not silently substitute ISO-SPLIT 6 or another port.

The following are proposed, fixed P1 baseline settings. Change them only in a versioned development comparison, then freeze the selected configuration for evaluation.

| Component | Baseline contract |
| --- | --- |
| Initial detection | Both polarities; absolute threshold 5.0 times the robust channel noise scale; stable segment/sample/channel tie order. Detection only seeds proposals and may miss low-SNR events. |
| Snippet support | 1.0 ms before and 1.0 ms after the center, rounded outward to sample positions; include extra renderer/filter history support explicitly. Initially require complete observed support; retain excluded candidates as unassigned. |
| Training snippet budget | At most 20,000 per acquisition group, selected at evenly spaced ranks of the eligible segment/time-ordered list. No random reservoir or truth-dependent selection. |
| Noise whitening | Apply the fixed observation transform, including required reference-subspace reduction, then preliminary AR and the appropriate observed fitting-coordinate covariance marginal. When fitting coordinates coincide with physical channels, a four-channel feature set may use the corresponding covariance submatrix. After a global coordinate reduction, derive and record the proposal's feature map and induced covariance; physical contact indices are not indices into the reduced covariance. Never take a four-channel slice of a densely whitened full-array trace and call it an independent likelihood. |
| PCA | Center with the training-snippet mean, compute CPU float64 full SVD/eigendecomposition with one recorded BLAS thread, and retain at most 8 supported dimensions. Reject eigenvalues below `1e-10` times the largest positive eigenvalue; all-zero rank returns insufficient support. |
| PCA feature scaling | Whiten the retained component scores by their training covariance with the same eigenvalue floor; retain the inverse map and basis. This feature scaling is distinct from voltage-noise whitening. |
| Basis canonicalization | The largest-magnitude loading is positive, with the earliest channel/lag feature winning ties. Group eigenvalues within `1e-10` times the largest eigenvalue, resolve each tied subspace by ordered projection of coordinate axes and deterministic orthogonalization, then whiten within it using its covariance. Record the decisions. |
| ISO-SPLIT settings | Freeze the complete compiled native defaults of the exact archived source above. P1-01 must enumerate and assert the resolved dip threshold, initialization/parcel settings, refinement switches, and iteration limits present in that source. An opaque moving `defaults` argument is not acceptable provenance. Do not invent wrapper arguments that the pinned API does not expose. |
| Cluster support | Fewer than 20 eligible snippets yields a provisional/unassigned proposal, not an accepted unit; preserve events for later residual-driven discovery. |
| Labels and limits | Canonicalize output labels by the earliest stable candidate ID in each cluster. Use stable feature-row ordering, fixed iteration/resource limits and an explicit failure on unsupported native behavior. Record any reached cap. |

The wrapper owns sorting, contiguous numeric layout, finite-value/rank checks, native-option manifest, canonical label mapping, and result validation. Inspect any native use of randomness, unordered iteration, thread reduction, or repeated-point handling. A fixed seed is necessary only if that particular build uses randomness and remains insufficient as a determinism proof. Do not add random jitter to duplicate snippets merely to make the native algorithm terminate; preserve multiplicity and handle the case through a documented, qualified path or return `unsupported_initializer` with the candidates intact.

Required P1-01 smoke qualification covers ten fresh-process repetitions of the same feature fixture; permuted input rows returned to their stable canonical order; duplicate rows; exact/near-rank-deficient snippets; tied eigenvalues; one supported cluster; unequal-size clusters; all-noise voltage; and known synthetic dictionaries hidden from initialization. Compare canonical labels, discovered counts, feature/basis hashes, and stopping reasons. Record native warnings and reject hangs, nonfinite output, or unexplained differences. Exact repeatability is claimed only for the pinned tested environment. Any deterministic fallback gets a separate `initializer_id` and its own fixed settings and tests; it must not be reported as ISO-SPLIT success.

Fit initial channel-specific templates in original voltage coordinates from the assigned snippets, then obtain cubic B-spline coefficients and a bounded residual-variation rank. ISO-SPLIT's count is an initial proposal. Accept provisional units through the penalized objective and stability/null controls; do not supply simulation truth counts. The candidate unit cap is a resource bound, not a biological truth. ISO-SPLIT's assumptions and implementation choices do not make the entire pipeline universally deterministic, count-free, or hyperparameter-free [S11–S12].

In low-SNR or heavily overlapping recordings, isolated snippets may not exist. Fall back to residual-driven template proposals or report insufficient support; do not fabricate confident units. Initialize motion to the anchored zero state. Start with only conservative background terms.

## 3. Propose sparse events against the residual

For a fixed state, match current templates to the residual in allowed channel neighborhoods. Propose all local improvements above a recorded threshold, rank by objective improvement, then segment/time/unit tie-break. Templates are centered by an explicit sample index plus fractional offset.

Test a small oversampled set of shifts for initialization, then optimize the continuous offset locally with the required P0-03 compact, C2 cubic B-spline renderer. Its coefficient convention, expanded support, and continuous first/second derivatives are specified in `02_mathematical_model.md`. The provided v1 linear interpolation remains a compatibility oracle: its gradients are valid almost everywhere, but slope discontinuities do not supply smooth timing curvature. Linear or bounded band-limited alternatives may appear in explicit ablations, not as an unspecified substitute for the baseline. Report timing accuracy relative to sample interval; sub-sample output is not proof of sub-sample information.

Score the whole superposition. When windows overlap, fit their amplitudes jointly using a nonnegative or bounded linear subproblem consistent with the amplitude prior. An extracellular template contains the observed positive/negative waveform polarity; nonnegative event amplitude scales that entire template. Do not flip the whole template as a supposed free sign gauge. A noise or no-event state must remain possible.

## 4. Refine times, amplitudes and assignments

Build initial overlap-connected proposal neighborhoods from physical waveform support. These are computational block choices, not independent likelihood or posterior components: dense innovation precision and the full composed waveform/preprocessing/filter/AR support can couple events on different physical channels and adjacent times. Expand joint solves to cover the statistical interactions, or make explicit conditional block updates against the full affected residual with other blocks held at their current state. In stable order, evaluate null, current and plausible competing hypotheses while retaining cross-block dependencies. Keep a bounded beam for large neighborhoods and report the approximation budget. Sequential subtraction alone is not a final overlap solution.

With topology fixed, optimize amplitude and fractional time using a deterministic constrained solver. Allow crossing an integer sample boundary by canonicalizing the index/offset pair. The center must stay in its source segment; local waveform support and masks control whether an event is sufficiently observed. Reject extrapolation across gaps.

A refractory prior is configurable and unit-specific where evidence exists. Use a soft penalty initially; do not impose an arbitrary universal hard refractory period that could delete burst events. Duplicate suppression should distinguish one event proposed twice from two distinct units firing together. Record boundary and near-refractory cases in diagnostics.

## 5. Update templates and constrained physiology

Estimate template coefficients from the recording with current neighboring-event predictions removed or fit jointly. Use smoothness/rank regularization and robust weights restricted enough not to erase hard spikes. Renormalize using the fixed gauge and compensate event amplitudes exactly. Align template time center to avoid exchanging template shift with every spike time.

### Avoid the split-burst self-consistency trap

P2-07 runs an early same-group merge-proposal pass after P2-01 and before P2-02 finalizes history-dependent physiology. A cluster of high-amplitude burst leaders and another of attenuated followers can each look stable if their histories are computed only within the original assignments. Treating those histories as fixed would prevent the merged model from expressing the very burst that could explain the split.

For each eligible pair in the same acquisition group, compute a masked, exposure-normalized cross-correlogram on the original clock. The proposed initial diagnostic uses 0.5 ms bins, signed lags covering at least -20 to +20 ms, and directional 2–10 ms counts. Pair those counts with multichannel footprint alignment in the original coordinates, allowing a bounded temporal shift and positive amplitude scaling. Fix eligibility thresholds, minimum evidence and stable pair ranking on development data; the lag interval is a proposal window, not a universal definition of a burst.

Generate a merge proposal only when both the CCG and footprint tests support trying it. Refit a joint hypothesis in which the event trains are combined, duplicate proposals are distinguished from real nearby events, and every previous-ISI/recovery feature is recomputed from the candidate merged ordering. Reset unobserved history at a segment boundary. Jointly fit nearby other-unit events so burst attenuation cannot absorb an actual collision.

Compete at least three explanations on the same voltage, masks, conditional prefixes and noise model: separate cells, a merged burst-capable unit, and a burst-capable unit overlapping another cell where supported. Include no-event/artifact alternatives when appropriate. An asymmetric 2–10 ms CCG can arise from coupled distinct cells, so no merge is accepted from a CCG threshold alone. Require complexity-aware training fit, held-out development prediction, compatible channel footprint, and collision/refractory diagnostics. Preserve the alternatives when they remain unresolved.

Introduce burst-dependent shape only after the fixed-template model is evaluated and early topology proposals are available. Possible covariates are the previous interspike interval and a bounded latent recovery state; they belong to the joint generative hypothesis, not observed ground truth. Cap the dimension and shrink variation toward the baseline. Compare with amplitude-only variation. P2-02 and P2-03 must alternate history, waveform, event reassignment, and identity proposals until their declared finite stability criterion or budget is reached. P2-03 finalization follows that joint loop; it is not the first opportunity to challenge a split burst. A per-spike unrestricted waveform destroys the meaning of unit identity.

## 6. Update relative motion and mechanics

Initially freeze source identities, event topology and normalized waveform basis while fitting a low-dimensional trajectory; then alternate. Work on motion knots rather than one free 3D vector per electrode per voltage sample. A trial knot spacing of 0.25–1 s is an engineering starting range, not a biological universal. Select temporal resolution through held-out evidence and sensitivity analysis; abrupt changes may require explicit change points or masked transitions.

Known rigid shanks use a rigid relative-motion parameterization. Flexible groups use a small calibrated deformation basis with a stiffness penalty and independent temporal penalty. Fix the global gauge and group centroids as appropriate. Do not add a free source-position field at the same time as unconstrained electrode trajectories and unconstrained spatial templates.

Check sensitivity/Hessian singular values, profile objectives and multiple fixed initializations. If a direction is unsupported, freeze it, widen its reported uncertainty or mark the estimate prior-dominated. A smooth regularized trace with no identifiable likelihood curvature must not be reported as recovered physical motion.

## 7. Control unit number and identity changes

Residual events can trigger a candidate birth. Recurrent structure within one unit can trigger a split. Similar units can trigger a merge. Every proposal uses a finite local search, a complexity penalty and a deterministic acceptance rule. A smaller residual after adding parameters is insufficient.

For a merge, jointly refit both event sets and inspect collisions, refractory evidence, waveform variation and held-out prediction. If identity is ambiguous, keep an alternative rather than committing a false certainty. For a split, allocate new stable IDs and retain lineage. Never assume post-hoc merging repairs every sorting error.

### Cross-group proposal and joint-fit stage, P2-06

After within-group candidates exist, examine cross-group evidence across the synchronized array/ring in stable group-pair order. This stage is part of the scientific plan, not deferred on the assumption that all tetrodes observe unrelated sources. Acquisition and mechanical groups remain immutable; statistical covariance, candidate neighborhoods, and unit identities have separate registries.

Compute two deterministic diagnostics on a fixed training/development schedule:

1. **Zero-lag cross-triggered averages.** Trigger on accepted events in one group and inspect spike-band voltage on the other at the same acquisition time, retaining a fixed lag window around zero. Preserve waveform polarity, channel order, valid-trigger counts and masks. Also inspect the corresponding model prediction and residual; a leave-trigger-component-out version prevents subtracting away the candidate shared footprint before testing it. Compute both trigger directions. Never align arbitrary peaks to manufacture zero-lag agreement.
2. **High-pass residual correlations.** Compute robust zero-lag and neighboring-lag correlations on synchronized, artifact-excluded residual samples in original channel coordinates. Record the fixed high-pass operator and compare with fixed shifted/block controls that stay inside valid clock segments. Separate this diagnostic from innovation-covariance estimation and from any dense spatially mixed display.

These summaries generate **JOINT-FIT proposals only**. Save the pair, supporting statistics, eligibility/sample counts, and proposed neighborhood. Two four-channel tetrodes can produce an eight-channel inference neighborhood without changing either acquisition group, adding a mechanics edge, or declaring a single neuron. Use a finite ranked proposal budget; repeated rejection must not cause an unlimited search.

Refit competing shared-source, distinct-correlated-cell, overlap, and supported common-reference/artifact explanations against the full affected likelihood. Require held-out predictive evidence together with footprint, collision and refractory evidence before any shared-unit identity change. A common electrical artifact or synchronized distinct cells can produce the same proposal statistics. Neither cross-triggered voltage nor high-pass correlation establishes physical wire convergence, contact distance, or a proximity threshold such as approximately 100 micrometres. Preserve the original separate-group state, unit/event lineage, compared hypotheses and objective versions so any accepted neighborhood or identity change can be rolled back.

Cross-group joint fitting uses the full AR/innovation operator on the summed physical-coordinate prediction. Statistical covariance already couples updates even when a shared-unit proposal is rejected. Do not equate rejecting shared neuron identity with setting cross-group noise covariance to zero.

Hyperparameter selection can use blocked cross-validation within designated development recordings. Guards must cover the entire composed waveform, observation/preprocessing, filter, and AR-history support, including the permitted timing shifts and conditional prefixes; a waveform-only guard is insufficient. Assign raw dependencies to one split before transforming, fit noise/features/templates only on training portions, and reset or exclude boundary outputs so no training or validation innovation consumes the other's samples or carried filter state. For a preprocessing filter with theoretically infinite support, declare and verify a finite truncation/error bound or process the partitions with separate states and discarded transients; do not silently assume finite support. Freeze the resulting scored sets for comparisons. The final held-out biological/test partition is reserved for evaluation, not accept/reject tuning. Distinguish an in-run validation block from the final benchmark test set.

## 8. Acceptance and stopping

With the same objective and observations fixed, continuous updates must improve the objective up to a declared numerical tolerance, or roll back. A robust IRLS update optimizes a surrogate; acceptance is checked against the actual declared robust objective. If priors, masks or model family change, start a new comparison record instead of presenting one continuous monotonic trace.

Use all of: finite iteration cap, relative objective tolerance, latent-step tolerance and topology-stability checks. Log `converged_local`, `iteration_budget`, `event_budget`, `numerical_failure`, `insufficient_data` or `unsupported_model`. Preserve the best accepted state even if the latest proposal fails. A deterministic restart schedule can try several interpretable initial states and select by a declared criterion; there is still no guarantee of global optimality.

## Pseudocode for the extended solver

```text
validate recording, transform, geometry, masks and configuration
fit training-only preliminary proposal-noise estimates
initialize templates/events with qualified pinned PCA/ISO-SPLIT, without truth
qualify and freeze the P2 AR/full-array innovation objective before P2 refinement
freeze a complete objective version and its parameter bounds
for each configured restart in a fixed order:
    state = apply restart's deterministic initialization
    best = score(state)
    for iteration in finite_budget:
        propose residual events with stable tie-breaking
        solve bounded local overlap hypotheses
        refine continuous event times and amplitudes
        propose same-group split-burst merges before finalizing history
        recompute histories under each joint topology hypothesis
        update constrained templates and physiology; retain burst-plus-overlap alternatives
        update permitted motion variables and background
        generate cross-group JOINT-FIT proposals from fixed voltage/residual diagnostics
        compare bounded birth/split/merge/neighborhood changes
        gauge-fix, validate and evaluate the full affected statistical objective
        accept and checkpoint, or rollback
        assess joint history/topology stability, noise adequacy and identifiability
    retain the best eligible state and unresolved alternatives
compare restarts without using test ground truth
quantify conditional alternatives and report calibration status
emit stable IDs, continuous clock times, native arrays and provenance
```

## Uncertainty computation

An initial implementation may enumerate a small joint hypothesis set around an event component, refit nuisance parameters and report objective differences. These are **profile scores**, not posterior probabilities. With explicit priors and a defined likelihood, a deterministic Laplace approximation or finite-hypothesis posterior approximation can be added; it must account for omitted hypotheses and expose approximation status.

Use the full temporal/channel precision implied by the qualified AR/innovation model for any posterior or Hessian computation. A scalar effective sample size is only a diagnostic summary and cannot stand in for that covariance. If autocorrelation or cross-lag checks fail, carry `noise_model_inadequate` and withhold a calibrated-posterior interpretation; tighter optimization of a misspecified iid likelihood does not fix that limitation.

Do not multiply independently normalized posteriors from physical overlap blocks: the composed operator and innovation precision can couple those blocks. Include the statistical interactions in a joint calculation or label each result as conditional on the other blocks, preserving those conditions and dependencies in the output.

A softmax over scores is not automatically calibrated. Include `no_event`, `unassigned_unit`, competing overlap explanations and `other_hypothesis` mass where meaningful. Joint overlap assignments must be retained for downstream resampling or sensitivity analysis; independent per-spike marginals can otherwise allow mutually inconsistent spike trains.

Evaluate probabilities with independent truth using proper scoring rules and reliability plots, with confidence intervals and separate burst, overlap and drift strata. For downstream replay/SWR analysis, compare plausible joint assignments or bounds. Do not imply that sorting uncertainty alone accounts for all downstream uncertainty or for undetected spikes outside the candidate set.

## Testable failure cases

Indistinguishable template pairs should generate ambiguity. All-noise traces should not be filled with extra units. A global coordinate shift that leaves relative geometry unchanged must not improve the identified likelihood. Rescaling a template and inversely rescaling its amplitudes must preserve voltage before gauge fixing. Strong artifacts should be masked/flagged, not become convincing novel cells. Near-gap events must never be rendered through unrecorded time.

The reference and scientific core must expose these failures as structured results so tests can assert behavior without relying on a plot or a reassuring summary.

## Human stop-and-review gates

The requested review pauses are scientific handoffs, not automatic metric thresholds. **Gate A** follows P1-02 together with the early P1-03 reader/proposal-noise work and an actual ten-second `.ncs` clip; provide source-clock/scaling evidence, initializer qualification, templates, events, and noise/residual diagnostics, then stop for human review before P2. A synthetic or unavailable clip does not satisfy the real-data portion. **Gate B** follows P2-03 finalization of the overlap/burst/identity loop, with P2-05/P2-06/P2-07 evidence and unresolved alternatives; provide collision and split-burst diagnostics, cross-group proposal outcomes, noise adequacy, held-out comparisons and rollback lineage, then stop for human review before motion/geometry work. Exact task prerequisites and review-state handling are defined in the backlog and execution instructions. No review gate or planned test is claimed passed by this document revision.

## Sources

References [S11–S14] resolve to the primary papers and official software documentation in `01_scientific_basis.md`. The fixed initializer settings, AR model, diagnostic windows, merge schedule, and acceptance rules above are proposed architecture choices; they require the listed implementation and scientific tests.


## v1.2 native initializer and qualified fallback

The default native candidate remains `initializer_id: isosplit5_0_2_3`. If its build or full repeatability/quality qualification fails on the target, P1-01 may explicitly select `initializer_id: si_isosplit_numba_0_106_0`, using the pinned low-level `spikeinterface.sortingcomponents.clustering.isosplit_isocut.isosplit` function with the same project PCA/snippet transform. This alternative uses Python/Numba and its own dependency profile; it is not a dependency-free NumPy implementation or an equivalent ISO-SPLIT5 algorithm. Do not silently run the complete `iterative-isosplit` detection/SVD/cleaning pipeline.

The two candidates use different input axes/layouts and settings. Fix initial labels, ordering, numerical controls and backend-specific settings; record the chosen identity and source/build hashes. Both must pass the qualification above. If neither does, return `unsupported_initializer` with a concrete diagnostic. Chapter 14 supplies the verified API, build controls and proposed fallback settings. A small successful native build fixture does not supersede these scientific gates.
