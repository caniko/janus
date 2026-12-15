# 13 — Review amendments and required evidence

Status: design revision, 12 December 2026. This page records changes to the implementation handoff. It does not assert that the planned scientific core, real-data runs, or review gates have been implemented or passed. `IMPLEMENTATION_STATUS.md` remains the capability inventory.

## Decisions that now govern implementation

| Review concern | Revised requirement | Implementation evidence |
| --- | --- | --- |
| Timing interpolation and curvature | P0-03 uses a compact C2 cubic B-spline renderer in PyTorch CPU float64. The v1 NumPy linear renderer remains an unchanged compatibility oracle. Linear interpolation is differentiable almost everywhere; its knot/curvature limitations motivate this choice. | Independent cubic evaluation, first/second derivative checks at knots and support edges, gauge/support invariants, timing accuracy and schema migration fixtures. |
| Ambiguous event indices | Schema v2 `sample_index` is segment-local, with `fractional_offset` retained. V1 storage-global indices are accepted only by the explicit legacy adapter. | Clock-preserving v1/v2 round trips with nonzero segment starts, fractional offsets and integer-boundary recanonicalization. |
| An unspecified clustering family | The proposed P1 baseline is robust noise whitening, deterministic sign-canonicalized PCA, and the author implementation `isosplit5==0.2.3` with its exact archive hash and a stable wrapper. All wrapper settings and compiled native defaults are frozen and recorded. | Fresh-process repeatability, row-order canonicalization, duplicate/degenerate data, count/null controls, finite failure behavior and build provenance. Determinism is qualified per build, not assumed from the method name. |
| Temporally colored residuals | P1 may use preliminary AR/covariance estimates for proposals. P2-05 introduces the full conditional likelihood: low-order AR in independent fitting coordinates, then separate instantaneous full-array innovation covariance with positive-definite shrinkage. | Robust spike/artifact-excluded training estimates, identical transforms on observations/predictions, stationary AR fits, conditional-prefix and log-determinant accounting, mask/gap reset checks, autocorrelation and cross-lag diagnostics. |
| Full-ring information lost at tetrode boundaries | Share noise statistics across the supported synchronized array/ring by default. Dense covariance couples group updates even without shared neurons; evaluate every accepted change against the complete affected statistical residual. | Local-coordinate rendering versus direct full-array likelihood comparison; correlated-group controls; visible lower-support approximation where full covariance is not estimable. |
| Mechanical and statistical connections conflated | Acquisition groups and mechanical graphs are immutable inputs. Noise covariance, joint inference neighborhoods and shared-unit identity are separate objects. | Cross-group covariance and eight-channel joint-fit fixtures leave hardware/mechanics metadata unchanged. |
| Cross-tetrode stage omitted | P2-06 uses deterministic zero-lag cross-triggered averages and high-pass residual correlations to generate JOINT-FIT proposals only. | Compete shared-source, correlated-distinct-cell and common-reference/artifact explanations using held-out prediction, collisions/refractory evidence and footprints, with lineage/rollback. No correlation-to-distance or automatic same-neuron rule. |
| Burst history stabilizes a false split | P2-07 proposes early same-group merges from asymmetric 2–10 ms CCGs plus footprint alignment before P2-02 finalization. Every merged hypothesis recomputes its history. P2-02/P2-03 subsequently iterate. | Split-leader/follower recovery, coupled-distinct-cell negative control, and burst-plus-overlap alternatives. A CCG alone never accepts a merge. |
| Autonomous implementation crosses a scientific decision point | Stop at the requested Gate A and Gate B with reviewable evidence. | Human review state and decision recorded; missing real-data evidence remains blocked rather than replaced by a synthetic success. |

## Noise-model interpretation

The first P2 likelihood deliberately conditions on a fixed prefix of each uninterrupted observed-channel run. The proposed order grid is 0, 1, 2, 4 and 8, with a common eight-sample prefix; initial order 4 is an engineering starting choice. Resets at gaps and mask-set transitions discard cross-boundary information and define a segmented conditional model. They do not reconstruct an exact stationary likelihood over missing samples. An exact initial-state/missing-data extension would need its own state-space treatment and validation.

The full-array innovation covariance is instantaneous. Per-channel or reduced-coordinate AR filters remove only temporal dependence that their model can represent; unexplained lagged channel dependence is a model-adequacy failure. Neither one scalar effective sample size nor an arbitrary variance inflation can replace the full covariance operator for posterior or curvature claims. The P1 diagonal/proposal baseline retains its limited interpretation until the P2 likelihood is qualified.

The full model and acceptance tests are in [02_mathematical_model.md](02_mathematical_model.md). The exact initializer pin, proposed parameter settings, stable wrapper, early burst pass and cross-group proposal rules are in [04_inference_algorithm.md](04_inference_algorithm.md). Primary-source support and the distinction between scientific evidence and proposed architecture are in [01_scientific_basis.md](01_scientific_basis.md), especially references S11–S14.

## Order of the two human reviews

**Gate A:** complete the P1 unknown-template baseline, early reader/proposal-noise work, and an actual ten-second Neuralynx `.ncs` evaluation before asking the human to assess templates, timing/scaling, residual/noise diagnostics, and deterministic initialization. Stop before P2 implementation proceeds. A missing lab clip is a specific missing prerequisite; no synthetic fixture counts as that real clip.

**Gate B:** qualify the P2 colored-noise model and overlap solver, run early split-burst and cross-group proposals, then finish the bounded identity/physiology alternation in P2-03. Present overlap, burst, cross-group confound, held-out predictive, noise-adequacy and lineage/rollback evidence. Stop for human review before motion/geometry work. Automated metric checks support the review; they do not supply the human decision.

The dependency graph and machine-readable review states are owned by the backlog and execution instructions. Task IDs P2-05, P2-06 and P2-07 denote colored noise, cross-group proposals and early split-burst proposals respectively. Their numbering is not permission to execute them after the already-finalized waveform/identity stage.

## Evidence still required

The new scientific fitting capabilities remain pending their implementation tasks. The package now includes a checked reference-only v1 event migration, an AST import-boundary guard, and a task-readiness/review-metadata checker; these do not complete the production v2 contract or grant scientific approval. In particular, full P1-01 qualification of the pinned ISO-SPLIT build remains pending (Chapter 14 records a later isolated build and narrow smoke check); the spline renderer and AR likelihood have not been coded here; no real `.ncs` clip has been processed by these planned methods; and neither Gate A nor Gate B has been approved. The existing supplied-template NumPy reference evidence remains evidence for that restricted reference only.


## v1.2 operational review resolution

The subsequent root-file audit led to companion-format ignore rules with a tested synthetic-fixture exception; optional dependency/build profiles; an explicit initializer fallback contract; a fifth readiness action; opt-in delivery-manifest verification; and an unambiguous local-NCS Gate A policy. Production v2 now explicitly requires relative event amplitudes and unit baselines together with segment-local timing in P0-02.

Two conditional concerns were already handled in v1.1: default demos used timestamped new paths, and normal package checks did not enforce snapshot hashes. V1.2 preserves those defaults and tests them. Generic JSON validation now excludes private recordings and deliberately malformed reader fixtures, whose dedicated tests own their validation.

The detailed build/fallback procedure and qualified scope are in [14_environment_and_launch.md](14_environment_and_launch.md). The full production amplitude contract is in Chapters 02, 05 and 11. No new biological sorting result or human scientific approval is implied by these operational changes.
