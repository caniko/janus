# 00 — Product scope and scientific success

## Outcome

Create a local, inspectable research application that jointly fits extracellular spike events and constrained waveform changes, exposes ambiguous assignments and keeps acquisition time and provenance intact. The practical starting point is a small number of four-contact tetrode groups, including the user's Neuralynx linear-track and sleep workflow. Higher-density rigid probes are an extension of the same contracts, with different geometric constraints and computational costs.

The novel research question is whether an explicit, constrained generative explanation improves identity, burst and overlap handling while representing uncertainty honestly. An offline-trained network is optional. Per-recording parameter estimation still occurs in the training-free mode; "zero training" means zero offline pretraining, not zero optimization or zero assumptions.

## Three separate products

| Layer | Deliverable | Evidence needed |
|---|---|---|
| Numerical reference | Small known-template synthesis/inference kernel | Correct forward sums, time conventions, masking, refinement and repeatability |
| Scientific prototype | Unknown-template/unit inference with constrained changes and exports | Independent simulations, paired recordings when available, ablations and calibrated limitations |
| Accelerated implementation | Efficient high-density inference and optional encoder | Accuracy-preserving speedup and bounded fallback behavior on unseen conditions |

The provided repository implements part of the first layer. The backlog describes the remaining work. Names such as "universal" are research aspirations and must not appear as supported capabilities.

## Initial decisions

1. **CPU before GPU.** Establish a float64 reference on short clips. PyTorch becomes the differentiable backend after the reference passes; NumPy/SciPy remains the oracle. GPU acceleration is measured, not required for initial development.
2. **Real clips early; offline before streaming.** P1-03 implements lazy NCS and local NWB input alongside initialization, with bounded DANDI access as an optional input adapter. Gate A requires a real ten-second NCS inspection in addition to unknown-template independent simulations. Ten seconds is not enough to validate long-term drift; progress to minute-scale clips and complete sessions after scientific review. Causal streaming remains P7.
3. **Fixed geometry before unconstrained geometry.** Known channel locations and group membership are input metadata. Fit a low-dimensional relative motion representation after fixed-template/unknown-template baselines are stable.
4. **Electrode mechanics is a prior.** Represent justified intercontact constraints with a positive-semidefinite block graph, anchored in calibrated units. Mechanical coupling, temporal motion smoothness, temporal noise correlation and spatial noise covariance are four different structures. Full-array covariance does not add mechanical edges. A very large penalty is not the implementation of a perfectly rigid probe; use an explicit rigid parameterization.
5. **Explicit forward field first.** Use channel-specific waveform bases for the tetrode baseline, then constrained spatial bases when geometry is known. A pretrained forward network changes the model family and gets its own experimental gate.
6. **CLI and files first.** A compact report and existing curation tools are sufficient. No cloud backend or new waveform editor is necessary to test the hypothesis.
7. **Ambiguity is a result.** Preserve alternatives and the unassigned/no-event hypothesis. Conditional likelihood scores and approximate posterior quantities have different schema labels.

## Initial supported use cases to implement

An investigator points the application at a recording manifest, channel groups and trusted scaling/time metadata, runs a deterministic configuration, examines events and residual diagnostics, compares ambiguous overlap hypotheses, curates in a compatible external tool and exports results with the original clock mapping.

For tetrodes, three different groupings are explicit: immutable acquisition/mechanical groups, statistical noise domains, and versioned inference neighborhoods. Unit identity starts local to each tetrode, while synchronized channels may share a full-ring empirical noise/artifact model. P2 includes deterministic cross-tetrode joint-fit proposals when cross-triggered waveforms and residual correlation warrant investigation. A proposal may combine two tetrodes into an eight-channel inference neighborhood; it does not change mechanical edges or prove physical convergence. Same-neuron identity is accepted only through a joint likelihood/model-complexity comparison, held-out evidence and negative controls for shared reference, artifacts and correlated distinct neurons. P4 carries this identity lineage through sessions and exports. No fixed 100 micrometre threshold is inferred from correlation.

For dense probes, use known shank geometry and low-dimensional relative tissue displacement before contact-specific deformation. A smooth drift trace is not itself proof of real physical motion; compare it with waveform-change alternatives and independent information where available.

## Non-goals of the first research release

Full multicompartment neuron reconstruction, unconstrained 3D recovery from four voltages, guaranteed global minima, laboratory diagnosis, automatic biological cell-type labels, automated scientific conclusions from replay/SWR analyses, a real-time closed-loop device and pretrained "foundation" models are outside P0–P4.

These are scope choices. They prevent an agent from spending the project on infrastructure or unsupported parameter estimates while leaving the underlying inference untested.

## Definition of a P4 research release

- A separate, validated reader layer preserves counts, units, sample validity and acquisition discontinuities.
- An unknown-template CPU implementation discovers candidate units from the recording, fits continuous spike times and bounded amplitudes, and treats overlaps jointly.
- A constrained waveform/motion model has demonstrated when it helps and when it fails; unidentifiable motion reports a flag or uses the simpler fixed-geometry model.
- Unit count and split/merge changes are governed by a documented objective and independent evidence rather than residual reduction alone.
- Event alternatives and uncalibrated/calibrated status survive export; curation is linked by stable event and unit identifiers.
- Long recordings can be chunked, resumed and reprocessed without crossing gaps or duplicating events.
- The release includes reproducibility records, an honest benchmark report, explicit hardware/dataset coverage and a user runbook.

Paired biological ground truth is a release evidence requirement for biological accuracy claims, not a reason to block all implementation. If unavailable, finish the engineering with synthetic and reader fixtures and mark the biological gate pending.

## Success is falsifiable

Before each research experiment, freeze the inputs, comparison method, output metric and acceptance threshold. A geometry model that lowers residual while worsening held-out identity is a failed hypothesis. A neural initializer that is faster only on training-like recordings and frequently misinitializes unseen probes has not passed the acceleration gate. A confidence model whose advertised 95% events are correct only 75% of the time on independent truth has failed calibration.

Negative results should simplify the model. The useful deliverable can be a robust explicit sorter with informative ambiguity even if flexible mechanics or neural acceleration adds no value.

## Mandatory scientific reviews

The requested human checkpoints are part of the execution contract. Gate A follows P1-02 plus early input/real-clip evidence from P1-03. Gate B follows the combined P2-03 overlap, burst-merge and cross-group diagnostic report. The agent prepares a concrete evidence packet and pauses at each gate; it cannot approve its own work or proceed into the gated phases because a test suite is green. After Gate B, the approved scope can proceed through P3/P4. Missing NCS data blocks the real-data portion of Gate A until the user supplies data or explicitly approves a documented change to that requirement. The package revision itself does not require either future gate to be approved.
