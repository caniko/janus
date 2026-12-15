# Optional amortization and learned forward models

Status: research and implementation plan for **P6–P7**. The delivered package contains no pretrained checkpoint, neural encoder, training corpus, or learned extracellular field. The NumPy/SciPy P0 reference remains usable without any training. The planned scientific core uses explicit bases and per-recording optimization before this document is activated.

**PyTorch 2.15.0 is the selected supported implementation target**, verified as a published release. [A4] It is not installed or tested by this documentation revision, and the reference package makes no claim of PyTorch/GPU execution. A target-specific lock and CPU float64 correctness run must precede any supported-backend claim; CUDA/driver/device validation is a separate gate.

## 1. Separate three optional changes

| Change | What it replaces | What remains authoritative | First release decision |
|---|---|---|---|
| Amortized event/template initialization | Expensive deterministic proposal and initialization work | The same explicit forward model, objective, and constrained refinement | P6, only after profiling finds a material bottleneck. |
| Learned forward correction/prior | Part of the waveform/field family or its regularization | A declared probabilistic/modeling assumption tested against independent data | P7 research feature, disabled by default. |
| Causal streaming engine | Offline scheduling, lookahead, and global revisits | A separately specified bounded-memory causal inference contract | P7 separate profile; no claim based on offline throughput. |

These are not a single all-or-nothing hybrid architecture. The first useful accelerator can predict only candidate event times, leaving waveform estimation and motion inference entirely deterministic. Add a more ambitious module only when its isolated contribution is measurable.

Freezing a network makes its parameters fixed; it does not make the entire application reproducible, its output calibrated, or its forward assumptions physically correct. Test-time optimization reduces a chosen objective. It cannot certify that an unseen probe or tissue configuration is in the identifiable, well-modeled regime.

## 2. Entry conditions for P6

Begin encoder training only after all of the following hold:

1. The zero-training solver passes the P0–P4 correctness gates for its declared scope and has independent evaluation results, including failure cases.
2. The objective, gauges, waveform support, time convention, unit identity policy, and candidate acceptance rules are versioned and stable enough to generate training targets.
3. Profiling identifies which initialization/proposal step consumes enough end-to-end cost to justify a learned accelerator.
4. A baseline can be run with `initializer=deterministic` without loading a checkpoint or importing the neural training dependency.
5. Training, validation, calibration, and final evaluation manifests exist. Their grouping prevents template, animal, morphology, and background leakage.
6. The recorded human decisions at Gate A (P1-02, P1-03 early readers, and an actual ten-second Neuralynx NCS clip) and Gate B (after P2-03) permit progression. Early local NWB fixtures support reader validation; optional DANDI access is not a prerequisite when disabled. A trained initializer cannot be used to bypass either scientific review.

If the core fails on its own simulation, a pretrained encoder is not a suitable fix. Resolve model, identifiability, or numerical errors before using that solver's outputs as teacher data.

## 3. Dataset construction

Maintain distinct target origins rather than one undifferentiated label folder.

| Target source | Inputs available to the learner | Target semantics | Main limitation |
|---|---|---|---|
| Controlled simulation | Voltage, metadata, optional known geometry | Known events and latent states under the simulator | Simulator mismatch and nonidentifiable latent parameters. |
| Independent biophysical simulation | Extracellular traces and documented generator conditions | Events plus only those physical variables observable in the chosen setup | Parameter coverage, morphology assumptions, and compute cost. |
| Solver distillation | Raw voltage and normal metadata | A particular solver's converged/stable solution and diagnostics | Inherits local minima, missed candidates, splits/merges, and model bias. |
| Unlabeled real recordings | Voltage, masks, verified metadata | Held-out reconstruction/self-supervised signal under an explicit protocol | Residual fit can reward biologically wrong explanations. |
| Independent paired ground truth | Same ordinary deployment inputs | Evaluation/calibration target for observed neurons, including uncertain reference membership when supplied | Limited observed cells/conditions and uncertainty in the reference measurement. |

Do not call teacher-generated labels independent truth. Training on solver outputs is **distillation**. A separate raw-voltage reconstruction objective may be self-supervised. Neither requires human-curated spike labels, but neither proves correctness without independent validation.

The paired-juxtacellular evaluation protocol in [06](06_validation_and_benchmarks.md) keeps `p_t`, surrogate truth realizations, reference-detector parameters, and evaluation matches in evaluator-only manifests. Frozen evaluation draws are statistical inputs to scoring, not training examples, pseudo-labels, candidate seeds, unit-count hints, stopping criteria, or calibration data. Splitting one recording into neighboring windows does not make its truth or waveform family independent. If a separate training/calibration cohort uses uncertain labels, define that cohort's measurement model and losses explicitly; neither harden probabilities at 0.5 nor claim that the labels are known events. Keep test-cohort detector fitting and reference scoring isolated from sorter training.

LFPy is a candidate simulation integration because its official API includes multicompartment cell models and explicit extracellular forward operators. [A1] Implement a version-pinned generator adapter, record its physical units and assumptions, and verify a tiny example before scaling data generation. Do not have the same renderer produce every training and evaluation waveform. Reserve entire morphology/geometry families and an independent forward approximation for evaluation.

Store each training example with source hashes, split IDs, simulator/model version, sampling rate, calibration, channel roles, geometry reliability, valid masks, noise parameters where known, and teacher objective/convergence diagnostics. Teacher parameters are targets only after the same canonical gauge used in deployment is applied. If multiple latent states fit equally well, retain alternatives or train only on observable quantities.

The v2 encoder boundary uses `segment_id`, segment-local `sample_index`, and `fractional_offset`. Import v1 storage-global teacher outputs only through the versioned legacy migration; store its provenance in the training manifest. Version the C2 renderer, amplitude/waveform gauge, full-ring covariance and temporal AR model, and cross-group joint-fit policy with the teacher. Changing one of these changes the target-generating procedure, even if the resulting array shapes are unchanged.

Teacher quality controls should reject or downweight nonconverged examples, severe unresolved residuals, support-boundary failures, and unstable split/merge solutions. Also retain a labeled challenge set of such failures; otherwise the learner never sees when to request fallback. Fixed alternative teacher starts can expose ambiguity, but agreement among biased starts is not independent validation.

## 4. Encoder interface

The encoder is a proposal provider, not a second output format. Its adapter consumes exactly the canonical recording window plus permitted context and returns a versioned `ProposalSet`. The numerical core validates and normalizes proposals before accepting them.

| Input | Requirement |
|---|---|
| Voltage window | Calibrated units and the declared preprocessing view. |
| Observation mask | Both missing samples and absent channels; zero padding alone must not encode absence. |
| Sample rate/time metadata | Supports the stated rate family; no implicit fixed-rate assumption. |
| Channel descriptors | IDs, group membership, role, and geometry when measured or specified. |
| Geometry reliability | Known, approximate, or unknown; an unknown position must not be encoded as a real zero-coordinate contact. |
| Optional existing units | Templates/state from prior chunks under the same run contract; no test labels. |

| Output | Requirement |
|---|---|
| Event candidates | Continuous time, proposed amplitude, local slot or template association, and score. |
| Optional template basis coefficients | Correct support, gauge, and shape; no unrestricted full-voltage reconstruction array. |
| Optional motion-state initialization | Only declared identifiable coordinates, with support limits. |
| Overflow/unexplained-signal flags | Explicit signal that proposal capacity was insufficient. |
| Model provenance | Checkpoint hash, training manifest hash, schema version, and compatibility profile. |

Avoid a fixed four-channel MLP as the universal architecture. A practical P6 design uses shared temporal channel encoders and a masked channel graph/set aggregation module, with edges derived from verified group membership and geometry where available. Unit slots are a set, and channel order is a serialization detail. Test channel permutation and channel-subset behavior explicitly. Relative geometry features do not automatically confer rotation/translation equivariance; either implement the desired equivariance or keep coordinates in the declared probe frame.

The number of proposal slots may be bounded for memory, but the number of neurons in a recording is not established by that bound. Residual-driven candidate search, slot replenishment, and unit birth/death remain available in the deterministic core. A window that overflows must be retried, partitioned, or marked incomplete, rather than silently dropping events beyond the slot cap.

Window-local slots do not constitute session-long neuronal identity. The existing deterministic identity/linking mechanism owns stable units across chunks, gaps, and behavioral epochs. The encoder may suggest a match but cannot silently recycle an ID.

## 5. Losses and training schedule

Start with the narrowest useful prediction task: candidate timing and detection score. Then evaluate template coefficients or constrained state initialization separately. A multihead network that predicts all latent variables from the first experiment makes failures hard to attribute.

Use permutation-invariant assignment between predicted and target unit/event sets. The assignment cost must respect time, waveform similarity, and missing evidence, and must not punish an arbitrary unit-label permutation. For physically nonidentifiable targets, supervise the rendered voltage or identifiable relative quantities instead of an arbitrary hidden 3D arrangement.

A proposed training objective is

\[
\mathcal L = \lambda_e\mathcal L_{event}
+\lambda_t\mathcal L_{time}
+\lambda_w\mathcal L_{waveform}
+\lambda_r\mathcal L_{heldout\ voltage}
+\lambda_s\mathcal L_{state}
+\lambda_o\mathcal L_{overflow}.
\]

This is a design template, not a fixed mathematical guarantee. Specify each term, its units, normalization, target availability, and masking in the experiment configuration. The state term is disabled for unknown/unobservable geometry. Train classification targets only under a defined event/hypothesis proposal process; output score calibration is a separate task.

For reconstruction training, prevent identity-copy shortcuts. Use a constrained generative decoder and hold out appropriate samples/channels/blocks. Document what neighboring information remains visible and whether temporal filtering leaks held-out samples into inputs. The learner must not achieve a low reconstruction loss by giving a nuisance field enough capacity to memorize the recording.

Progression:

1. **Teacher imitation:** reproduce high-confidence deterministic proposals on simple, independently held-out examples.
2. **Simulation diversity:** add overlaps, burst waveform changes, masked channels, drift, and calibrated noise/artifact variation, retaining their true condition labels for stratified evaluation.
3. **Real-data objectives:** add approved unlabeled recordings with constrained held-out reconstruction; keep benchmark labels sealed.
4. **Short unrolled refinement, optional:** train an initializer for performance after a fixed small number of deterministic steps. The deployed refinement algorithm remains independently testable.
5. **Calibration and release comparison:** freeze weights, fit any allowed calibration layer on its own split, and compare the entire pipeline to the zero-training baseline.

Curriculum changes are logged. Training augmentations must transform the target consistently: channel permutations reorder geometry and calibration, time shifts move event times, and gain changes update physical amplitudes. Arbitrary waveform distortions are not automatically biophysical; tag synthetic augmentations and test their consequences. Do not augment away valid scientific information, such as relative inter-channel amplitude, without deciding whether it is part of the task.

Include challenge examples with shared-reference contamination across tetrodes, correlated/AR background, synchronous **distinct** neurons, and burst-linked waveform changes. These prevent a proposal encoder from learning that waveform correlation, common noise, or a short-lag cross-correlogram implies one neuron. Cross-group and burst-CCG suggestions remain proposals to the same constrained joint-fit and held-out acceptance rules. Preserve negative cases in evaluation even if teacher filtering excludes them from the initial imitation curriculum.

## 6. Deterministic deployment and fallback

The deployment sequence is:

1. Validate input, checkpoint compatibility, calibration, channel roles, and time map.
2. Produce encoder proposals with frozen parameters and evaluation behavior.
3. Normalize proposals into the deterministic core's gauge and schema; remove invalid support and duplicate proposals by stable rules.
4. Run the same objective-controlled refinement used by the zero-training path.
5. Inspect residual, proposal coverage, support saturation, conditioning, and out-of-distribution diagnostics.
6. If prescribed criteria fail, run a deterministic alternative initialization/residual search within a recorded operation budget; retain the better valid solution under the same objective plus predefined held-out diagnostics.
7. If evidence remains insufficient, return an incomplete/ambiguous status with retained alternatives, rather than a confident result.

Fallback thresholds come from validation, not from unseen benchmark labels. A network novelty score is one diagnostic; unfamiliar acquisition metadata, missing geometry, saturation, and unexplained voltage are independently useful checks. A low objective can still conceal model misspecification, so passing these checks does not prove biological truth.

PyTorch documents that exact reproducibility is not guaranteed across releases/platforms and provides deterministic-algorithm controls that can error when no supported deterministic operation exists. [A2] Pin `torch==2.15.0` in the optional backend profile together with precision, hardware, reductions, seeds, and thread settings; do not silently substitute the environment's installed torch. Use deterministic failure/fallback rather than a warning that silently accepts nondeterministic operations. Test the actual selected accelerator path; an `eval()` call alone is not a reproducibility test.

The encoder forward pass can disable gradients. **Latent-variable refinement cannot be wrapped in blanket inference mode when it needs gradients.** Freeze network weights while keeping differentiation with respect to latent variables. PyTorch's inference-mode documentation distinguishes that mode from model evaluation and restricts subsequent autograd use of tensors created inside it. [A3] Use an explicit boundary that creates suitable ordinary tensors for refinement, and test that latent gradients remain nonzero while weight gradients stay absent.

Use an iteration/evaluation budget and deterministic stopping tolerances for the reproducible offline profile. A wall-clock deadline can change the number of accepted steps across runs; if a streaming profile uses deadlines, record truncated status and a separate reproducibility contract. Save the reason for every fallback and the exact initializer used by the final solution.

## 7. P6 release comparison

For each registered benchmark, compare deterministic-only, encoder-only diagnostic output, encoder plus refinement, and deterministic initialization plus the same refinement budget. Include the encoder's load/inference/transfer costs. Encoder-only is an ablation, not the default scientific result.

Apply the identical hard-truth matcher and the identical recorded probabilistic-truth draw bank to all four arms. Retain per-draw metrics and use paired differences; an expected F1 is not interchangeable with F1 computed from expected TP/FP/FN. Reference-label uncertainty, within-recording correlation, and between-animal uncertainty remain distinct in the report. An apparent speedup cannot compensate for a new shared-reference or synchrony-driven merge failure.

A practical starting release target is at least 2x end-to-end speedup with no more than 0.01 absolute F1 reduction on the specified independent suite, no concealed subgroup failures, and no deterioration of the registered calibration/selective-risk metrics. The validation document defines how to interpret these proposed thresholds. Also report teacher disagreement, refinement iteration counts, fallback frequency, and the added memory footprint.

If the acceleration fails the gate, keep the module experimental and preserve the deterministic default. A slower model that improves an identified hard regime can be offered as a separate option only with explicit evidence and scope. No model is downloaded automatically during a normal zero-training run.

## 8. P7 learned forward correction

A forward-model change changes the inverse problem's assumptions. It is not simply a speed optimization and should not be mixed into the P6 encoder comparison.

Start with a bounded residual correction to the explicit field/basis model rather than a network with enough capacity to reproduce any voltage window. Specify its input domain, support, smoothness, spatial decay/boundary behavior where applicable, normalization, and condition variables. Enforce or verify the amplitude/template gauge and declared invariances. The correction must not use a unit's desired labels or the full target recording as an unrestricted decoder input.

Separate nonlinear neuron dynamics from extracellular mixing: burst-dependent waveform changes can arise through source state even when a chosen extracellular volume-conductor approximation is linear in source currents. A learned model should name which part it approximates. A network trained on a fixed simulator inherits that simulator's tissue and conductivity assumptions.

Required ablations are explicit model alone, explicit model with a richer analytic basis, frozen learned correction, and any allowed per-session correction adaptation. The last of these has a higher overfitting risk and is disabled by default. Compare held-out voltage, event/identity accuracy, motion sensitivity, and uncertainty calibration on independent morphology/geometry/background families and paired recordings.

Version checkpoints as scientific artifacts: architecture/config, training data manifest, data permissions, source code commit, preprocessing/calibration, gauge, supported hardware/geometry profiles, evaluation report, known failure cases, hash, and license. A checksum identifies weights; it does not establish accuracy. A checkpoint incompatible with the current renderer/objective schema is rejected rather than silently loaded.

## 9. P7 causal streaming

Define maximum future lookahead, chunk/hop sizes, cold-start behavior, unit birth/death rules, motion-state memory, allowed revisions, dropped-input handling, and latency deadlines before coding a streaming path. Offline zero-phase filters and whole-session template fitting are not causal operations.

Distinguish provisional events from finalized events. Any revision carries an event-ID lineage and a revision time. Benchmark median and tail latency, memory growth, deadline misses, and scientific accuracy against the offline result on a replayed source stream. Real-time throughput means sustaining acquisition plus bounded latency under the declared load, not finishing a preloaded file faster than its duration.

## Sources

- **A1:** [LFPy official documentation](https://lfpy.readthedocs.io/en/latest/), retrieved 2026-12-12. Candidate simulator API; no bundled generator or checkpoint is claimed.
- **A2:** [PyTorch 2.15 reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html), retrieved 2026-12-12. This is the selected future backend profile; installation and test evidence are still required.
- **A3:** [PyTorch inference-mode documentation](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html), retrieved 2026-12-12.
- **A4:** [PyTorch 2.15.0 version-specific PyPI record](https://pypi.org/project/torch/2.15.0/), released 2026-10-28; retrieved 2026-12-12. Release availability is not a claim that this package has executed that version.

The encoder architecture, training objectives, fallback policy, and release thresholds above are proposed project decisions. They require implementation and evaluation; they are not reported experimental results.
