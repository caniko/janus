# Scientific basis, claims, and research boundaries

Status: implementation specification; evidence checked on 2026-12-12.

## 1. What this project is trying to establish

Build an offline, reproducible spike sorter whose accepted events reconstruct the measured voltage under an explicit generative model. Begin with a per-recording solver that uses no pretrained neural network. Add low-dimensional motion and mechanically coupled deformation only when experiments show that the extra parameters are identifiable. Finally, use a trained recognition model to propose the same latent variables faster, retaining the explicit solver as an independently executable baseline.

This is a research program with a practical implementation path. Neither a differentiable equation nor a decreasing residual establishes that its inferred neurons, motion, or uncertainties are biologically correct. The implementation must preserve that distinction in its APIs, plots, documentation, and benchmark reports.

The initial scientific contribution is the combination of explicit overlapping-event reconstruction, constrained relative electrode geometry, and auditable ambiguity. A claim of universal sorting or physical recovery of freely moving electrode contacts requires evidence beyond the initial package.

## 2. Corrections to the motivating proposal

| Motivating statement | Interpretation used by this package | Consequence for implementation |
| --- | --- | --- |
| The generative model is a deterministic inverse problem. | The forward map is deterministic conditional on latent variables. The statistical observation model includes noise. Inversion can be nonunique and optimization nonconvex. | Distinguish the forward operator, objective, optimizer, and uncertainty model. |
| Zero training gives zero domain shift. | No offline training removes dependence on a pretrained dataset. It does not remove mismatch in the waveform family, conductivity, artifact model, noise, or mechanical assumptions. | Benchmark changes in probe geometry and tissue statistics even for the untrained solver. |
| Coordinate descent solves the exact model. | Each update may solve a restricted subproblem. Joint unit discovery, geometry, waveform, and event estimation generally remains approximate. | Report objective values, stopping conditions, initialization sensitivity, and unsupported cases; do not call the result an exact inverse. |
| Frozen network weights imply deterministic runtime. | Determinism also depends on kernels, numerical precision, reduction order, threading, tie breaks, and runtime environment. | Provide a strict reference mode and a separately measured accelerated mode. |
| Deterministic variational inference guarantees repeatability. | Some variational implementations use Monte Carlo estimators. Even deterministic updates need controlled numerics. | Use analytic expectations or a declared fixed integration rule when possible; record any seeded sampling. |
| A stiffness prior lets voltage recover tetrode splay. | A prior can select plausible solutions from an underdetermined family without making the data informative about geometry. | Default to fixed tetrode geometry; expose estimated deformation as experimental and prior-dependent. |
| A neural field learns the physics missing from an analytical field. | A learned field can approximate a chosen simulation family. Its accuracy on real tissue remains an empirical question. | Keep an explicit-field baseline; test simulation mismatch and changes in the learned operator separately. |
| Refinement makes unseen hardware adaptation clean. | Refinement can improve fit while exploiting an incorrect model. It cannot recover information absent from the recording. | Require predictive and event-level validation in addition to reconstruction loss. |
| Confidence is a posterior probability. | Residual margins and normalized fit scores are not automatically calibrated probabilities. | Store score semantics and calibration provenance beside every uncertainty quantity. |

These corrections narrow the initial claims while preserving the user's main architectural idea: separate the generative model from the inference engine, and amortize only after the standalone solver is useful.

## 3. Established foundations

### 3.1 Continuous Basis Pursuit and blind sparse deconvolution

Ekanadham, Tranchina, and Simoncelli formulated spike identification as sparse blind deconvolution and developed block-coordinate optimization for approximate MAP estimation. Their later unified framework used Continuous Basis Pursuit to represent events at continuous-valued times, including overlapping waveforms. This supports a network-free starting point. It does not establish a globally solved joint problem with freely moving electrode geometry or arbitrary unit counts. See [S01] and [S02].

Implementation implication: start with a finite event dictionary, continuous temporal interpolation, explicit amplitude fitting, and deterministic waveform updates. Unknown unit count is an additional model-selection problem. The scaffold's interpolation and local search should not be described as a full reimplementation of CBP unless the relevant constrained basis formulation is actually implemented and checked.

### 3.2 Modern template and drift baselines

The Kilosort4 paper describes template deconvolution, drift handling, and graph-based clustering. Its evaluations include deliberately nonstationary simulations, and it discusses differences between simulated and real waveform statistics. Use Kilosort4 as a strong practical comparator, not as ground-truth labels. Its published performance cannot be transferred directly to this project's datasets or hardware. See [S03].

DARTsort is useful as a modular reference for statistical clustering and motion-aware sorting. The official repository retrieved for this package explicitly labels the project work in progress and does not recommend production use. Pin the exact revision in any experiment; do not treat the repository's moving default branch as a stable benchmark. See [S04].

### 3.3 Amortized source localization

Hurwitz and colleagues used a variational autoencoder for amortized inference of spike source location on high-density arrays. This establishes that amortization is useful for a related subproblem. It does not establish a universal neural sorter, a globally correct initializer, or adaptation to arbitrary four-contact geometry. See [S05].

Implementation implication: first train an encoder to predict candidate events and useful initial parameters for the existing model. Freeze the forward family. This creates a controlled comparison of inference engines. Changing the recognition model and the generative model simultaneously would confound the source of any improvement or failure.

### 3.4 Extracellular forward physics

LFPy 2.0 implements extracellular forward modeling based on volume conduction, including compartment contributions and anisotropic media. In the stated quasistatic, ohmic approximation, extracellular potentials are linear in transmembrane currents. Membrane dynamics and burst-related current changes may be nonlinear even when propagation through the medium is modeled linearly. A single dipole is not a generally adequate near-field description of all neuronal morphologies. See [S06].

Implementation implication: call a spline or low-rank empirical field an explicit field approximation. Reserve "biophysical forward model" for an operator with specified source currents, geometry, conductivity, contact integration, and acquisition response. A simulator can support independent stress tests without becoming a required runtime dependency.

### 3.5 The November 2026 awake benchmark is real, with limits

The motivating claim can be traced to Saccomano and colleagues, *Systematic Spike Sorting Errors Revealed by Juxtacellular Ground Truth in the Awake Brain*, posted 3 November 2026. At retrieval it is a preprint, not a peer-reviewed journal article. It reports 16 paired juxtacellular/extracellular neurons in awake mice and evaluates four sorters. The authors report structured errors associated with bursts and putative overlaps and argue for uncertainty-aware output. Their juxtacellular labels are themselves probabilistic. This is relevant evidence for the test matrix, not a guarantee that any particular probabilistic sorter fixes those errors, nor an exhaustive benchmark of every probe family. See [S07].

### 3.6 Simulation and evaluation infrastructure

MEArec provides a configurable simulator with controls relevant to drift, bursting, synchrony, and noise. SpikeForest demonstrates reproducible evaluation across paired and synthetic ground-truth datasets. Use these as independent references for the validation design, while recording each dataset's coverage and ground-truth limitations. A simulator using the same basis as the estimator is a unit test, not an independent demonstration of biological validity. See [S08] and [S09].

### 3.7 A concrete, qualified initialization baseline

Magland and Barnett's ISO-SPLIT method clusters low-dimensional data using tests of unimodality and does not require the final cluster count as an input under its stated assumptions. The official implementation also exposes algorithm settings in some interfaces. Neither the paper's description nor a random seed establishes that every implementation, input ordering, numerical build, or wrapper is deterministic. See [S11] and [S12].

The proposed P1 baseline is noise-whitened snippets, a sign-canonicalized deterministic PCA basis, and the author-maintained `isosplit5==0.2.3` implementation behind a stable wrapper. The version and source archive hash are fixed in the inference contract. P1-01 must qualify repeated execution, label canonicalization, duplicate/degenerate snippets, finite search limits, and stable ordering before that build can be called deterministic. The selected cluster count is a proposal, not a measured neuron count; detection thresholds, feature dimension, snippet support, native settings, and later model-selection penalties remain consequential choices. Do not describe the complete pipeline as universally count-free or hyperparameter-free.

### 3.8 Smooth timing and colored noise are model decisions

The proposed P0-03 scientific renderer uses a compact cubic B-spline basis with continuous first and second time derivatives. Cubic-spline continuity and B-spline evaluation conventions are documented by SciPy [S13]; the exact support, coefficient basis, boundary handling, and PyTorch differentiation contract below are this project's design choices. The existing NumPy linear interpolation remains a v1 compatibility oracle. Piecewise linear interpolation permits first derivatives almost everywhere; its knot behavior and discontinuous curvature are the reasons it is not the selected scientific renderer, not an assertion that automatic differentiation is impossible.

The proposed P2-05 likelihood models temporal noise through low-order per-channel (or independent fitting-coordinate) autoregression, followed by a separate instantaneous innovation covariance across the supported full array/ring. The causal innovation filter and the distinction between conditional and exact initial-state likelihoods follow standard autoregressive conventions [S14]. Applying the same temporal operator to observations and predictions, resetting at discontinuities, and including covariance normalization are mandatory. This is a proposed noise family whose adequacy must be checked through residual autocorrelation and cross-lag diagnostics; independent scalar AR fits do not guarantee that all cross-channel temporal structure is removed.

## 4. The central identifiability problem

An electrode does not directly observe a neuron's location, an electrode's absolute position, or a cell's morphology. It observes sampled voltage differences after acquisition and referencing. Several changes can therefore produce similar data:

- moving the contact relative to a neuron;
- changing the neuron's waveform during a burst;
- changing event amplitude;
- changing a spatial field's coefficients;
- changing the reference or background;
- replacing one unit by two sufficiently similar units;
- assigning overlapping events differently.

The unrestricted model can trade these explanations against each other. If both neuron positions and contact positions move together, relative distances can be preserved. Template amplitude and event amplitude also share a scale ambiguity. An arbitrarily flexible time-varying field can absorb motion completely.

The project's design inference is that unrestricted joint fitting is unsuitable as the first milestone. Reduce degrees of freedom in a declared order, and reopen them only after a discriminating experiment.

### Four contacts do not support arbitrary physical reconstruction

Four contact traces can contain rich temporal information, but they do not automatically identify twelve independent spatial coordinates over time, plus unknown source locations, conductivities, waveform changes, and amplitudes. Repeated spikes help only under additional assumptions that tie observations together. A mechanically plausible estimate may be almost entirely prior-driven.

For tetrodes, the default is a fixed channel-footprint model with explicit amplitude and waveform variability. If contact coordinates are approximate or unknown, preserve that uncertainty in metadata. Do not invent a precise tetrode geometry to make the spatial model run. Geometry experiments can use independently measured contact positions, controlled movement, or a constrained one-parameter deformation; report exactly what information was supplied.

### Dense arrays offer information, not a proof of uniqueness

Known contact spacing and repeated observations across depth can constrain relative motion more strongly. Begin with one displacement coordinate per mechanically rigid group, then test whether adding deformation improves recovery on independent data. Motion is relative to the chosen reference frame; it is not automatically literal probe motion in an anatomical coordinate system.

### Cross-tetrode evidence is a scientific stage, with separate relations

The recording must retain four distinct concepts:

| Relation | What it may connect | What the connection establishes |
| --- | --- | --- |
| Acquisition group | Channels wired or acquired together. | Immutable source/hardware metadata. |
| Mechanical graph | Contacts with independently justified mechanical coupling. | A declared displacement prior; no neuronal identity. |
| Statistical noise covariance | Simultaneously observed channels, including separate tetrodes where supported. | Correlated residual innovations; no mechanical bond or shared neuron. |
| Joint inference neighborhood | Channels provisionally fitted together, possibly two tetrodes as an eight-channel neighborhood. | A model-comparison domain; shared-unit identity remains a hypothesis. |

Share full-array/ring noise statistics by default when synchronized data, masks, and sample support permit a stable estimate. A block-diagonal mechanical prior does not justify a block-diagonal noise covariance. Dense spatial whitening mixes channel coordinates, so independent sorting of the resulting four-channel slices is not equivalent to fitting the full-array likelihood. Render physically local waveforms in the original channel coordinates and score their total prediction with the full statistical operator.

P2-06 restores cross-group analysis explicitly. Deterministic zero-lag cross-triggered averages and high-pass residual correlations may propose joint fitting of groups; they must not automatically label two units as one neuron, infer physical convergence, or assert a distance such as approximately 100 micrometres. Correlated firing of distinct cells and common-reference artifacts are alternative explanations for these statistics. Resolve a proposed shared source only through held-out predictive evidence, collision/refractory diagnostics, and a consistent multichannel footprint, preserving lineage and rollback. Changes to an inference neighborhood never rewrite acquisition or mechanical group membership. These are safeguards derived from competing explanations of the observations, not a validated physical-localization method.

The same caution applies within one tetrode. A leading spike and attenuated burst followers can initialize as different clusters. A history model fitted only within those split assignments may then make the split appear self-consistent. The proposed remedy is an early same-group merge proposal from asymmetric 2–10 ms cross-correlograms together with aligned footprints, followed by recomputation of history under the joint merged event train. Coupled distinct cells can produce the same short-lag asymmetry: a cross-correlogram alone cannot authorize a merge. Keep distinct-cell, burst, and burst-plus-overlap alternatives through the joint comparison.

## 5. Scientific implementation ladder

| Level | New capability | Parameters kept fixed | Required falsification test |
| --- | --- | --- | --- |
| R0: numerical core | Reconstruct and fit events with a supplied template dictionary. | Geometry and dictionary. | Exact synthetic sum, overlap, fractional timing, masks, and reproducibility. |
| R1: zero-pretraining sorter | Infer templates and unit proposals from the recording. | Geometry; fixed waveform family. | Distinct, similar, missing, and duplicate units without oracle initialization. |
| R2: constrained motion | Infer shared low-dimensional relative displacement. | Known contact layout; restricted field basis and calibrated scale. | True motion versus burst-only amplitude change; recovery under independent generator. |
| R3: mechanics experiment | Infer a small number of permitted deformation modes. | Mechanical group graph and uncertainty; anchored frame. | Zero-deformation negative control, prior sweep, and unsupported-axis diagnostics. |
| R4: amortized initialization | Predict the R1–R3 initial state with a trained encoder. | Same forward family and objective as the standalone solver. | Held-out animal/lab/probe split; fallback must recover a valid standalone run. |
| R5: learned forward extension | Replace or augment the field model. | Explicit version of the generative model and calibration protocol. | Independent physiology, acquisition transfer changes, and operator ablation. |

These are scientific capability levels, not a requirement to train a network or infer deformation before the project can be useful. R0 must be labeled a reference prototype, especially if supplied templates come from synthetic truth. Passing R0 is not completion of R1.

## 6. Experiments that could reject the central assumptions

1. **Amplitude-only change:** generate or select a burst-dependent amplitude change without motion. If the motion estimate changes systematically, the model has not separated physiology from geometry.
2. **Motion-only change:** move sampling positions with fixed source currents. Require recovery of the supported displacement coordinate after the declared frame alignment.
3. **Field mismatch:** generate with a different spatial and temporal family from the fitted basis. Compare event accuracy, not just residual.
4. **Indistinguishable units:** include two units whose observed templates coincide. Require ambiguity or an unresolved unit group rather than confident invented identities.
5. **Prior dominance:** vary the mechanics strength over a preregistered range. If geometry changes substantially with little likelihood change, report it as weakly identified.
6. **No spikes:** run noise, low-frequency background, and artifacts without neurons. Unit birth must have a false-event control.
7. **Adversarial overlap for the model:** overlap different units and make one event burst-attenuated. Compare the correct mixture with one-event and artifact explanations.
8. **Unknown count:** omit a genuine template and add a duplicate one. Evaluate births and merges without providing the true count to the estimator.
9. **Acquisition mismatch:** change front-end filtering, contact gain, sample rate, or reference. Report whether explicit metadata and recalibration suffice.
10. **Missing observations:** remove a contact or introduce a recording gap. Ensure confidence decreases where information is lost, and that no cross-gap waveform is fabricated.
11. **Initialization sensitivity:** run a fixed, declared set of deterministic initializations. Stable objectives with different identities are a multimodality warning.
12. **Downstream distortion:** assess effects on burst statistics, pairwise temporal relations, and replay analyses using independently known events. Sorting metrics alone do not characterize all scientific consequences.
13. **Colored-noise misspecification:** generate temporally correlated noise with both instantaneous and lagged channel dependence. Check whether the proposed AR-plus-innovation model removes each component; retain an explicit failure when cross-lag dependence remains. Compare uncertainty with a misspecified iid likelihood, without treating an effective-sample-size scalar as a full covariance correction.
14. **Cross-group confounds:** contrast a shared footprint spanning two groups, synchronized distinct cells, and a common-reference artifact. Joint-fit proposals should preserve the alternatives; no proposal statistic may directly create a shared neuronal identity or mechanical edge.
15. **Split-burst trap:** deliberately initialize burst leaders and attenuated followers as separate units. Recompute history after an early merge proposal and compare against two genuinely coupled cells and a burst overlapping another cell.

For all synthetic tests, store generator parameters and ground truth in a separate namespace inaccessible to the sorting call. Synthetic labels must not enter initialization, stopping decisions, geometry fitting, or hyperparameter selection on the final test split.

## 7. What uncertainty must mean

The implementation must distinguish:

| Output | Valid interpretation | Invalid interpretation |
| --- | --- | --- |
| Residual improvement | How much one accepted event helps the declared objective. | Probability that the event is a biological spike. |
| Best-versus-alternative score gap | Separation among the evaluated explanations. | Proof that no unenumerated explanation exists. |
| Local conditional hypothesis probability | Probability under an explicit local model and candidate set, with stated nuisance treatment. | Full posterior over the entire recording. |
| Calibrated probability | Empirical reliability on a declared validation distribution. | Guaranteed calibration on every animal or unfamiliar probe. |
| Motion interval or curvature diagnostic | Local uncertainty under the chosen gauge and model. | Anatomical localization certainty. |

Export a useful event list even before probability calibration exists, but mark its scores as uncalibrated. Preserve unresolved alternatives. For a collision, two events can both exist; uncertainty cannot be represented solely as a categorical choice between "Unit A" and "Unit B" at one time.

## 8. Reproducibility is an explicit contract

The strict mode targets repeatability in a pinned execution environment, with fixed precision, controlled thread counts, deterministic tie-breaking, explicit initialization, and deterministic kernels. Accelerator mode targets measured numerical agreement under a stated tolerance. Cross-device or cross-release bitwise equality is not a blanket promise; PyTorch's reproducibility guidance expressly distinguishes these cases. See [S10].

A repeated run can be reproducibly wrong. Reproducibility checks, numerical verification, and biological validation therefore remain separate gates.

## 9. References

All links below are primary papers, author-hosted papers, or official project documentation. Access date: 2026-12-12. Publication dates refer to the displayed paper metadata, not search-engine crawl labels.

- **[S01]** Ekanadham C, Tranchina D, Simoncelli EP. *A blind sparse deconvolution method for neural spike identification*. NeurIPS 24, 2011. <https://proceedings.neurips.cc/paper/2011/hash/e0ec453e28e061cc58ac43f91dc2f3f0-Abstract.html>
- **[S02]** Ekanadham C, Tranchina D, Simoncelli EP. *A unified framework and method for automatic neural spike identification*. Journal of Neuroscience Methods 222:47–55, 2014. <https://www.cns.nyu.edu/pub/eero/ekanadham13-reprint.pdf>; metadata: <https://pubmed.ncbi.nlm.nih.gov/24184059/>
- **[S03]** Pachitariu M, Sridhar S, Pennington J, Stringer C. *Spike sorting with Kilosort4*. Nature Methods 21:914–921, published 8 April 2024. <https://www.nature.com/articles/s41592-024-02232-7>
- **[S04]** DARTsort official repository, retrieved 2026-12-12. <https://github.com/cwindolf/dartsort>. The repository state and installation instructions may change; benchmark a pinned revision.
- **[S05]** Hurwitz C, Xu K, Srivastava A, Buccino A, Hennig M. *Scalable Spike Source Localization in Extracellular Recordings using Amortized Variational Inference*. NeurIPS 32, 2019. <https://proceedings.neurips.cc/paper/2019/hash/f12f2b34a0c3174269c19e21c07dee68-Abstract.html>
- **[S06]** Hagen E, Næss S, Ness TV, Einevoll GT. *Multimodal Modeling of Neural Network Activity: Computing LFP, ECoG, EEG, and MEG Signals With LFPy 2.0*. Frontiers in Neuroinformatics 12:92, published 18 December 2018. <https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2018.00092/full>
- **[S07]** Saccomano Z, Khaghani B, Bullins Shugg R, McKenzie S, English DF. *Systematic Spike Sorting Errors Revealed by Juxtacellular Ground Truth in the Awake Brain*. bioRxiv preprint, version 1, 3 November 2026. DOI: 10.64898/2026.10.29.762918. <https://pmc.ncbi.nlm.nih.gov/articles/PMC13780604/>
- **[S08]** Buccino AP, Einevoll GT. *MEArec: A Fast and Customizable Testbench Simulator for Ground-truth Extracellular Spiking Activity*. Neuroinformatics 19:185–204 (2021); first published online 9 July 2020. <https://link.springer.com/article/10.1007/s12021-020-09467-7>; official software: <https://github.com/SpikeInterface/MEArec>
- **[S09]** Magland J, Jun JJ, Lovero E, Morley AJ, Hurwitz CL, Buccino AP, Garcia S, Barnett AH. *SpikeForest, reproducible web-facing ground-truth validation of automated neural spike sorters*. eLife 9:e55167, 19 May 2020. <https://pmc.ncbi.nlm.nih.gov/articles/PMC7237210/>
- **[S10]** PyTorch official documentation. *Reproducibility*. <https://docs.pytorch.org/docs/stable/notes/randomness.html>. Versioned page retrieved: <https://docs.pytorch.org/docs/2.15/notes/randomness.html>.
- **[S11]** Magland JF, Barnett AH. *Unimodal clustering using isotonic regression: ISO-SPLIT*. arXiv:1508.04841v2, revised 18 May 2016. <https://arxiv.org/abs/1508.04841v2>.
- **[S12]** ISO-SPLIT author implementations: <https://github.com/flatironinstitute/isosplit5> and Python wrapper <https://github.com/magland/isosplit5_python>. Proposed package pin and published archive digest: <https://pypi.org/project/isosplit5/0.2.3/>. The release identifies version 0.2.3 and source SHA-256 `583cbb38711363a3d68a0a9ca616917fd2dca7c40978e901ae1168f679d045c2`; full initializer qualification remains pending; Chapter 14 records the narrower v1.2 native build smoke check.
- **[S13]** SciPy official documentation. *BSpline* and *CubicSpline*. <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html>; <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html>. These document the mathematical representation and continuity, not the correctness of a future PyTorch implementation here.
- **[S14]** SciPy official documentation. *lfilter*, including difference equation and initial-state conventions: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lfilter.html>. Statsmodels official documentation. *AutoReg*, including conditional likelihood and common hold-back for lag comparisons: <https://www.statsmodels.org/stable/generated/statsmodels.tsa.ar_model.AutoReg.html>. These are convention references, not a claim that either stock routine implements the proposed robust, masked multichannel likelihood unchanged.

The novel equations and proposed tests in this package are design specifications, not claims that these exact methods have already been validated by the cited work.


### v1.2 implementation qualification

The native ISO-SPLIT5 package and the SI Python/Numba ISO-SPLIT-family alternative have separate backend identities and qualification requirements. Their build/API evidence and source links are recorded in Chapter 14. Neither a package name nor one repeatable fixture establishes accuracy or determinism across degenerate inputs or toolchains.
