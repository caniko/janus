# Validation, benchmarks, and release gates

Status: P0 includes a runnable known-template reference and its tests. The broader experiments below are **specified work**, not achieved results. Numeric targets in this document are proposed engineering gates. They must be recorded before examining a locked evaluation split and may be changed only with a documented protocol revision.

## 1. What each validation level can establish

| Level | Data | Legitimate conclusion | Conclusion it cannot support |
|---|---|---|---|
| Kernel correctness | Hand-computed small arrays and analytic identities | Scaling, masks, support, interpolation, and optimization updates follow the stated equations. | Accuracy on animal recordings. |
| Matched synthetic | Simulator and fitter share a model family | Recovery in a controlled identifiable case; regression detection. | Biological realism or robustness to misspecification. |
| Mismatched synthetic | Independent simulator, different waveform family, unmodeled artifacts | Sensitivity to specified departures from the inference assumptions. | Complete coverage of tissue variability. |
| Injected real background | Independent known waveforms added to held-out real data | Recovery of injected events under that background and injection procedure. | Exhaustive detection accuracy for the unknown original neurons. |
| Paired ground truth | Simultaneous independently measured spikes and extracellular voltage, with reference uncertainty retained | Performance for the measured neurons and conditions under a stated reference-measurement model. | Exhaustive truth for every extracellular unit, or infallible reference labels, unless independently established. |
| Unlabeled deployment | Held-out animal/probe recording | Fit diagnostics, stability, runtime, curation burden, and observed failure patterns. | Ground-truth precision, recall, or calibrated probabilities by residual alone. |

A shared simulator and renderer are valuable unit-test instruments. They are an inverse-crime risk if their good scores are offered as independent scientific validation. Maintain those fixtures, but place independent simulation and real paired data in a separate evaluation tier.

Do not use the test set to choose the number of units, template family, mechanics strength, event penalty, matching tolerance, or calibration. Automated evaluators may read truth; fitting workers receive only the permitted recording, metadata, initialization configuration, and any explicitly supplied training templates. Use separate input manifests and a test that fitting still works when the truth file is unavailable.

This separation includes probabilistic reference labels: candidate truth times, `p_t`, surrogate draw banks, juxtacellular detector parameters, reference matches, and error categories are evaluator-only inputs. Neither an encoder nor the deterministic solver can read them to initialize, train, tune a prior/noise model, select a unit count, stop refinement, or calibrate its own scores. Truth-model construction and any fitting on the juxtacellular channel must be disclosed separately from sorter fitting.

## 2. Dataset organization and leakage control

Assign a stable dataset ID, source license/permission, animal/session/probe identifiers when known, acquisition settings, data hash, and clock provenance. Store the split assignment in a committed manifest. A split by neighboring windows is insufficient when the same neurons, recording noise, templates, or simulated morphologies appear in both parts.

For biological recordings, split by animal where feasible and report the weaker grouping if only session-level separation is possible. Hold out probe geometries and acquisition families for the geometry-generalization claim. For simulated data, split morphology identity, waveform generator seeds, geometry families, drift trajectories, and background recordings. A seed alone is not independence if identical templates are reused.

For self-supervised per-recording adaptation, state which recording samples the model sees. An external held-out-animal claim can permit unsupervised adaptation to that animal's raw data only when the protocol explicitly says so and never exposes its labels. Report this transductive protocol separately from a frozen-model protocol.

Dataset permissions and documented access are a prerequisite to downloading benchmark data. The package should ship only tiny synthetic fixtures or legally redistributable examples. Do not copy complete animal recordings into Git or an implementation ZIP.

## 3. Hard and probabilistic reference evaluation

### Hard reference and Hungarian matching

Evaluation is invariant to unit labels. For each eligible truth/prediction unit pair, compute the maximum count of one-to-one event matches within the same continuous interval and time tolerance. Use stable matching/tie rules; an event may not match two events. Form pairwise agreement scores, choose a global one-to-one unit assignment, and then count matched and unmatched spikes. Preserve unmatched units in the report rather than discarding them from averages.

For exhaustive ground truth:

\[
P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad
F_1=\frac{2TP}{2TP+FP+FN},\quad
J=\frac{TP}{TP+FP+FN}.
\]

Report zero-denominator conventions explicitly. Include per-unit, macro-averaged, and micro-averaged results; pooled spikes can hide failures of low-rate neurons. Track duplicate/oversplit units, merged units, missed units, and unmatched predicted units separately. Unit count is not an accuracy metric by itself.

The official SpikeInterface comparison API supports explicit timing tolerance, Hungarian unit matching, and an `exhaustive_gt` distinction. [V1] Target the locked 0.106.0 profile and use it as an independent comparison where feasible. Validate the project's matcher on hand-constructed ties, duplicate spikes, label permutations, and unmatched units. Do not inherit a library default silently. SpikeInterface's integer-time comparison is a compatibility check; the canonical matcher also evaluates continuous times from schema v2 without rounding away fractional offsets.

Recommended reporting tolerances are 0.1, 0.2, and 0.4 ms, recorded as absolute error bounds. These are project evaluation choices, not statements about achievable timing resolution. Also report continuous timing error in samples and seconds for correct matches. A coarse 0.4 ms count score cannot demonstrate sub-sample timing accuracy at 30 kHz.

With partial paired ground truth, evaluate recovery and timing for the observed neuron(s). A matched cluster's contamination relative to an observed neuron can be evaluated when that neuron's reference spike train is complete over the interval. Do not count every unmatched extracellular unit as a false positive, and do not claim population-wide precision from a single observed cell. Retain the observation interval and ground-truth detection limitations.

### Awake juxtacellular evidence and its limits

Saccomano et al.'s original awake-mouse preprint (3 November 2026; DOI **10.64898/2026.10.29.762918**) reports 16 paired neurons. Its abstract estimates that about **75% of false negatives were detected but assigned elsewhere**, while approximately half of false positives in the best-performing sorter were associated with attempted resolution of putative overlaps. These are dataset/sorter-specific estimates from probabilistic reference and waveform analyses, not a population-wide law or proof that every short-lag event is an overlap. [V2] The requested approximately **45%** figure should be used only with its precise full-text denominator/analysis; the currently retrievable primary abstract supports “approximately half,” not that exact number. The preprint is not peer reviewed.

The estimates motivate joint tests of burst variation, overlap, reassignment, and uncertainty. They do not imply that merging clusters repairs the errors, that overlap causes every associated error, or that a proposed generative model already solves them. Report sample size, animal/session coverage, reference quality, sorter versions and the selected unit matching when comparing with the study. An exact study replication must pin its original full Methods and analysis implementation; the project protocol below is explicitly a reproducible evaluation design, not an unverified claim to reproduce every preprint detail.

### Probabilistic truth and a fixed K=1000 draw bank

Represent a candidate reference event at time `t` by `p_t`, its probability of belonging to the observed reference neuron **under the reference-measurement model**. `p_t` is not the extracellular sorter's confidence, an extracellular detectability probability, or a label to be forced to zero/one by an arbitrary threshold. Store candidate ID/time/segment, membership probability, measured-channel provenance, eligibility interval, timing uncertainty if available, and truth-model version. Validate finite probabilities in [0,1] and record excluded or unmodeled reference events.

For the registered **conditionally independent membership model**, draw

\[
z_t^{(k)}=\mathbf 1\{u_t^{(k)}<p_t\},\qquad
u_t^{(k)}\sim\mathrm{Uniform}(0,1),\qquad k=1,\ldots,K,\quad K=1000.
\]

Each `z^(k)` produces one complete surrogate reference train over the eligible interval; it does not perturb the sorter's predictions. Generate and record the draw bank once before comparing sorters. Use identical draws for every method, ablation, timing tolerance and repeat run. Archive the actual uniforms or memberships, deterministic candidate ordering, RNG algorithm/version/state, `p_t` and draw hashes. This reproducibility requirement is stronger than merely retaining a seed. Report Monte Carlo error and increase K only through a recorded protocol change when it is material.

Run the same one-to-one event matcher for each realization. For unit correspondence, preregister one strategy: the default project report selects one stable Hungarian map from the average pairwise agreement over the shared draw bank and then scores every draw with that map. A per-draw rematched Hungarian result is a separate sensitivity analysis estimating a different, more adaptive quantity. Never select the best draw or the best map separately for every displayed metric. Retain unmatched predictions and partial-truth restrictions in every realization. If reproducing another study, preserve its mapping/aggregation rule and label differences from this default.

For each metric `M`, distinguish the expected score from the score of expected counts:

\[
\widehat{\mathbb E}[M]=\frac1K\sum_{k=1}^{K}M(TP_k,FP_k,FN_k),\qquad
M(\overline{TP},\overline{FP},\overline{FN}).
\]

These are generally different because the ratios are nonlinear. For one prediction and one possible true event with `p=0.5`, with no other events, expected F1 is 0.5 while F1 of mean counts is 2/3. Label both estimands if both are useful; do not call the latter the expected F1. For micro scores, pool eligible counts **within a draw**, compute the score, then average draws. For macro scores, average the registered unit-level scores within a draw before the outer draw average. Preserve the same unit weights, zero-denominator conventions, and partial-truth denominators across methods.

Report per-draw counts/scores, expected precision/recall/F1, their truth-realization distributions, paired method differences using the shared bank, and sensitivity to the reference-model assumptions. The draw distribution describes uncertainty conditional on that model; its quantiles are not automatically a frequentist confidence interval for a population of neurons. Marginal `p_t` values alone do not specify correlated membership uncertainty. Bursts, shared detector drift, and within-recording contamination can correlate errors; an independent-Bernoulli bank cannot recover those correlations. Where a validated joint reference model exists, draw whole dependent trains from it. Otherwise state the independence assumption, retain burst/recording blocks in sensitivity analyses, and avoid asserting full uncertainty coverage.

Separate three levels: Monte Carlo integration error at finite K; uncertainty in reference labels/model/calibration; and sampling variability across neurons, sessions and animals. Use clustered intervals or a fixed recorded hierarchical resampling schedule for the last level. A thousand surrogate trains from one neuron remain one measured neuron. Synthetic p=0/1 cases must reduce exactly to the hard matcher, and tiny enumerated uncertain cases must agree with exact expected metrics; these are meaningful acceptance tests for the evaluator, not claimed tests in the delivered reference.

## 4. Benchmark matrix

Run the reference kernel on four channels first. Exercise 16-channel grouped tetrodes during P4, with independent groups and shared clock metadata. Expand to representative high-density channel counts after P5 memory gating. Every row reports event metrics, unit metrics, objective components, uncertainty status, runtime, and peak memory where applicable.

| Axis | Required cases | Primary question |
|---|---|---|
| Signal strength | Clearly separable, threshold-adjacent, and buried | Does the method become appropriately uncertain instead of inventing confident units? |
| Number of units | 1, 2, and larger-than-initial-slot count | Can discovery add/delete units without duplicate solutions? |
| Coincident events | Separate; partial waveform overlap; near simultaneous; identical channels | Are overlaps recovered, or correctly marked ambiguous where indistinguishable? |
| Burst state | Amplitude attenuation, width/polarity changes within declared bounds | Does the model preserve unit identity while avoiding unlimited waveform flexibility? |
| Motion | None, rigid, smooth nonrigid, abrupt, and unsupported deformation | Are improvements due to identifiable motion rather than template overfitting? |
| Mechanics | Correct grouping, no stiffness, incorrect stiffness, disconnected groups | Does a prior help in the supported regime and reveal its sensitivity? |
| Background | Independent noise, colored noise, cross-channel correlation, mains, LFP transients | Can nuisance components absorb noise without erasing spike evidence? |
| Ring noise | Full-ring cross-tetrode covariance, shared-reference contamination, channelwise temporal AR, nonstationary covariance, masked channels | Does covariance/AR fitting improve held-out likelihood without absorbing real spikes or fusing distinct units? |
| Cross-group identity | One neuron visible on several groups; distinct neurons with correlated waveforms; independently known synchronous neurons; unequal SNR and a shared reference | Does joint fitting preserve real shared sources while rejecting false cross-group duplicates and merges? |
| Burst-CCG proposals | Burst-related split units, genuinely coupled distinct neurons, common drive, jittered/shifted controls | Are CCG-assisted proposals checked against waveform/joint-fit alternatives rather than treated as identity proofs? |
| Acquisition defects | Saturation, dead channel, partial mask, sample dropout, reset | Are invalid observations excluded without fabricated continuity? |
| Boundaries | All sub-sample phases near chunk and segment boundaries | Are spikes neither duplicated nor lost as chunk size/origin changes? |
| Initialization | Cold deterministic, alternative fixed starts, supplied templates, optional encoder | How much does performance depend on the initializer? |
| Geometry shift | Withheld layout, channel permutation, withheld channel subset | Are invariances implemented, and does unseen hardware trigger fallback? |

Define signal-to-noise ratio independently of the model's normalized amplitude parameter, for example maximum-channel peak-to-peak voltage divided by the known simulated noise standard deviation, and record the precise definition. On real data a robust estimated noise scale is a diagnostic, not known truth.

Define collisions two ways: waveform-support intersection and temporal separation bins, such as 0–0.1, 0.1–0.25, 0.25–0.5, 0.5–1, and 1–2 ms. State whether the bin is one-sided or absolute separation. Analyze same-unit bursts separately from different-unit collisions. Do not enforce an inter-unit refractory period that deletes real synchronous events.

## 5. P0–P4 correctness gates

The table below gives proposed gates for the implementation milestones. The delivered test log is the only evidence for which tests already pass.

| Phase | Gate | Acceptance condition |
|---|---|---|
| P0 | Shape, finite values, and scaling | Invalid dimensions and units fail early. Masked nonfinite observations do not contaminate the loss; unmasked nonfinite observations fail. |
| P0 | Superposition and fractional rendering | Independent construction agrees within declared float64 tolerance; verify overlapping atoms and interpolation knots. |
| P0 | Known-template easy recovery | On frozen high-SNR fixtures, target event F1 >=0.98 at 0.2 ms and no spurious unit duplication. This does not certify unknown-template discovery. |
| P0 | Repeated deterministic fit | Same scientific arrays and scientific hashes on repeated identical locked-environment runs. Exclude timestamps and wall-clock measurements from this equality claim. |
| P0 | Mechanics primitive | Graph stiffness is symmetric PSD within numerical tolerance; group translation is a declared null mode; independent groups have no accidental coupling. |
| P1 | Unknown-template initialization | Recover predefined separable units without loading supplied true templates; rerun with renamed/permuted truth labels unchanged. |
| P1-03 | Early local readers, depends on P0-02 | Bounded local NCS and NWB reads preserve channel IDs, scales, offsets, segment-local indices and clocks; include explicit timestamps and an NWB electrode-region fixture. No full-session allocation for a ten-second read. DANDI integration tests are conditional on enabling that optional adapter; offline mocked transport tests are permitted. |
| P2 | Objective-controlled refinement | Each accepted block move satisfies the declared objective acceptance tolerance; failed searches revert. Fit improves without violating support/normalization constraints. |
| P2 | Held-out voltage | Compare on withheld sample blocks or channels under a leakage-aware masking protocol, not only fitted residual. A lower training residual alone cannot pass. |
| P2 | Full-ring covariance and temporal AR | Compare diagonal, block-per-tetrode, full-ring, and AR variants on independent stationary/no-spike controls and real-background injections. Check PSD/stability, masks, boundary halos, calibration, held-out likelihood and event accuracy; reject spike absorption. |
| P2 | Cross-group joint inference | Keep one shared-source positive case and synchronous-distinct/shared-reference negative cases. Accept a cross-group identity only under registered joint-fit and held-out criteria; retain unresolved alternatives when evidence is insufficient. |
| P3 | Identifiability | Deliberately nonidentifiable cases are flagged; geometry error reported only for identifiable quantities after gauge alignment. |
| P3 | Mechanics ablation | Added deformation improves predefined independent cases without degrading stationary controls beyond the registered tolerance. Otherwise keep it experimental. |
| P4-03 | Session robustness and export fidelity | Extend P1-03's early readers to full-session gaps/resets/unequal coverage/recovery and preserve scale, provenance, sub-sample times and event IDs through supported exports. |
| P4 | Chunk invariance | Interior event agreement >=0.99 at 0.1 ms across predefined chunk sizes/origins in stationary synthetic fixtures; inspect every disagreement near boundaries. |

The stated recovery numbers apply only to easy, frozen fixtures whose expected separability is documented. Difficult examples need a performance curve and a rejection/uncertainty criterion. Do not turn a failure on truly ambiguous voltage into a requirement to hallucinate its hidden truth.

Gradient checks are required when the PyTorch scientific core arrives. The planned compact C2 spline renderer must have continuous voltage, first derivatives and curvature across **integer sample times** and support boundaries under its declared boundary construction. Evaluate at every knot and at `knot +/- epsilon`, including overlap and mask cases; compare analytic/autodiff timing gradients and Hessian-vector or second-derivative checks against independent finite differences over a step-size sweep. Do not exclude the integer knots that motivate the C2 choice. Verify spline coefficients, amplitudes and allowed motion coordinates as well. Discrete birth/death, unit reassignment and candidate selection remain outside the smooth derivative contract. The reference's linear fractional renderer is not evidence that these future C2 checks pass.

### Required human gates

**Gate A closes only after P1-02 and P1-03**, with a permission-cleared, actual ten-second Neuralynx **NCS** clip loaded through the early reader and a human review of scale, electrode/channel order, timestamps/gaps, raw-voltage snippets, initialized templates/events, residuals and failure flags. Local NWB fixtures remain an early reader requirement; they do not replace the NCS clip. The optional DANDI adapter does not block this review when disabled. The packet includes the exact manifest, resource usage and scientific hashes. The human records accept, revise, or stop; a synthetic benchmark or an automated report does not stand in for that decision. Missing NCS data leaves the gate pending unless the user explicitly changes that requirement.

**Gate B follows P2-03 joint refinement** and another recorded human decision. Compare pre/post-refinement fits, held-out voltage, timing/curvature checks, overlaps/bursts, reassignment alternatives, full-ring covariance/AR ablations and cross-group false-merge controls. If refinement reduces residual by absorbing spikes into noise or combining synchronous distinct neurons, the gate fails regardless of a favorable aggregate score. Broader geometry and learning phases wait for this review.

## 6. Identifiability experiments

Construct paired latent states that produce indistinguishable voltage under a known symmetry. The test should demonstrate the symmetry and the effect of the gauge constraint, not require recovery of one privileged hidden representation. Required cases include source/electrode translation, source strength versus template amplitude, unit-label permutation, and a flexible waveform family that can mimic displacement.

For physical motion experiments, hold fixed enough information to make the tested quantity observable, such as known nominal probe geometry, restricted motion axes, and a fixed/calibrated field family. Report displacement relative to the chosen reference, with residual and prior sensitivity. Sweep stiffness, motion smoothness, and template flexibility independently. If the estimated displacement changes drastically under similar fits, classify it as prior-dominated or weakly identified.

A tetrode with four voltage channels does not receive a free 3D localization ground truth merely because a model emits coordinates. Tests must include a counterexample with multiple geometries fitting equally well. The deployable result must support a template-space or low-dimensional relative-state mode when physical reconstruction is unsupported.

## 7. Uncertainty and calibration

Start with reproducible diagnostics: objective difference between candidate assignments, conditioning of the local fit, leave-one-event-out evidence, sensitivity to allowed initializations, and residual misfit. These are scores. A softmax over scores is not automatically a posterior and does not become calibrated because it sums to one.

For a candidate component, alternatives must include the null model, plausible single-unit explanations, and allowed overlapping explanations. Report whether probabilities are conditional on a limited proposal set. Candidate recall imposes a ceiling: excellent classification among proposed events says nothing about completely missed events. Add a detection calibration experiment and an unmatched-event rate.

When a probability layer is introduced, reserve a separate calibration set. Report Brier score, negative log score, reliability diagrams with event counts, and selective risk versus coverage. For continuous timing or displacement intervals, report empirical interval coverage and width against known truth. Measure all of these by signal strength, overlap, burst, drift, and hardware subgroup. A good pooled plot can hide systematic overconfidence in the exact regime that matters scientifically.

Use animal/session-clustered uncertainty intervals for benchmark estimates. Deterministic reporting may use a fixed, recorded resampling schedule; determinism of deployment does not forbid statistical resampling in evaluation. If only one animal or few observed neurons are available, report that limitation rather than presenting spike-level bootstrap intervals as independent-population evidence.

With uncertain reference labels, calibrating a sorter's output against `p_t` is conditional on the reference measurement model. Do not interpret that comparison as perfect biological calibration. Propagate reference uncertainty with the fixed bank, disclose dependence between the measurement process and any evaluated evidence, and separate label-model sensitivity from confidence in the sorter's probability layer. Test scores and probabilities most carefully in burst-plus-overlap, shared-reference, and cross-group synchrony strata.

Suggested P4 calibration gate, if sufficient independent truth exists: calibration error <=0.05 in predefined, adequately populated bins, with bin counts and uncertainty intervals; and monotonic reduction in empirical error as low-confidence events are withheld. These are engineering starting points, not established guarantees. If data are insufficient, ship scores and abstention flags, with probability fields absent.

## 8. Downstream physiology and signal preservation

Maintain a parallel analysis branch from calibrated recorded voltage. Perform LFP/SWR detection on that branch under its own documented preprocessing. The sorter's residual, nuisance field, and spike-subtracted signal are optional research products. They may change event amplitudes or oscillations and must not silently become the physiological reference.

On synthetic and paired datasets with known event structure, compare firing rates, interspike intervals, burst counts, autocorrelograms, cross-correlograms, population coactivity, and alignment to predefined behavioral/ripple events. For linear-track/sleep studies, evaluate whether errors preferentially alter short-lag synchrony, replay order, and ripple-associated recruitment. Use known or independently specified structure; do not choose a desired biological outcome and tune sorting until it appears.

Compare at least these analysis policies: all selected point estimates, a prespecified confidence threshold, and an uncertainty-aware sensitivity analysis. Marginal event probabilities alone do not describe the joint covariance of correlated ambiguous assignments. If downstream inference needs joint event alternatives, consume the component-level hypotheses; do not independently resample marginals and claim a faithful joint posterior.

## 9. Performance and reproducibility

Measure total elapsed time including input reads, initialization, optimization, output, and accelerator transfer. Separate cold and warm runs. Report recording seconds processed per elapsed second, maximum RAM/VRAM, channel count, unit count, spike rate, precision, hardware, software lock, and objective stopping conditions. Throughput on a short synthetic clip is not a full-session guarantee.

P5 should demonstrate bounded working memory on increasing duration with a fixed chunk budget. Record the expected growth in output/event storage separately. Test restart from a completed checkpoint and safe cleanup after interruption. Never load a full high-density broadband session just to estimate its shape.

Reproducibility tiers:

- **Reference:** fixed CPU/software/threads, identical inputs and scientific output arrays.
- **Accelerated:** fixed GPU, driver, runtime, deterministic kernels where available; failures of deterministic execution are visible errors or documented fallback.
- **Cross-platform:** toleranced numerical/functional agreement, not a promise of bitwise identity across hardware and libraries.

The P6 encoder gate compares both quality and end-to-end cost against the same zero-training baseline. Suggested target: at least 2x end-to-end speed improvement without more than 0.01 absolute F1 loss on registered independent tests and without worse uncertainty calibration or subgroup failures. This is a future acceptance target, not a forecast. If refinement dominates runtime, optimize the actual bottleneck instead of training an encoder merely because one is available.

Offline processing may use future samples. A causal streaming claim requires a separate P7 test with a maximum lookahead, acquisition-to-output latency distribution, late revision policy, and bounded state. Faster-than-recording offline processing is not equivalent to real-time operation.

## 10. Required report artifact

Each benchmark produces a machine-readable result plus a concise report containing configuration and hashes, dataset/split lineage, enabled capabilities, metrics and tolerance definitions, stratified failures, calibration status, objective and prior contributions, resource measurements, and excluded intervals. Include failed and unsupported cases. Compare to appropriate baselines with equal data access; supplied true templates must be labeled as oracle assistance.

For probabilistic reference data, also emit candidate truth provenance, `p_t`/draw-bank hashes, K and RNG metadata, unit-map policy, per-draw counts and metrics, weighting/aggregation conventions, and separate Monte Carlo/reference-model/clustered sampling uncertainty. Report the exact hard-truth comparator alongside expected metrics. The frozen manifest must let an evaluator rerun scoring with no access from the fitting process to any reference file.

Use the deterministic reference as a debugging baseline, a simple threshold/template pipeline as a practical baseline, and current established sorters where their hardware/data assumptions apply. Comparison versions and parameters must be frozen before final evaluation. Do not claim universality from winning one benchmark or reject a useful physical model merely because it cannot identify unobservable coordinates.

## Sources

- **V1:** [SpikeInterface comparison documentation](https://spikeinterface.readthedocs.io/en/latest/modules/comparison.html), retrieved 2026-12-12; implementation target 0.106.0. Validate the locked API rather than inheriting defaults.
- **V2:** Saccomano Z, Khaghani B, Bullins Shugg R, McKenzie S, English DF. *Systematic Spike Sorting Errors Revealed by Juxtacellular Ground Truth in the Awake Brain*. Original bioRxiv preprint, 2026-11-03; DOI [10.64898/2026.10.29.762918](https://doi.org/10.64898/2026.10.29.762918). [Primary manuscript record](https://pmc.ncbi.nlm.nih.gov/articles/PMC13780604/); [PubMed abstract and bibliographic record](https://pubmed.ncbi.nlm.nih.gov/43060350/). Retrieved 2026-12-12; full-text access was intermittent, so unverified Methods details and the exact 45% denominator are not asserted as replicated.

The benchmark matrix, numerical targets, fixed-draw storage policy, estimand definitions, negative controls and human gates are project design decisions. Their specification is not evidence that the shipped known-template reference implements or passes them.
