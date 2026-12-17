# Implementation status — Gates A and B approved by operator policy

**Explicit CPU v1.0: do not ship. Sealed v6: FROZEN (0 stageable independent
sessions; 5 provenance-verified 12-ch 20 kHz `hc-1` rats unstageable pending
blind extraction, author confirmations, approved ADR-34, and distinct sealed
KIASORT authorization). P6: NO-GO.** No training started. Keep the ADR-29
closures, `varying_cross=False`, collision and pickup freezes, and the
m15 history-follower branch closed.

## Current decision: ADR-32

V5 failed both tiers (`verification/sealed_paired_v5.json`). All 16
opened recordings are development evidence only. Keep the four retired
Boyden families, siblings and windows excluded along with earlier
exclusions. No new data staging or reference access. The
[ADR-32 criteria](docs/12_decisions_and_risks.md#adr-32--require-one-biological-comparison-and-a-margin-before-v6)
replace both ADR-31 tracks.

`scripts/check_adr32.py` checks opened receipts against the fixed panel,
including the 11 identifiable cells. It compares Production with seeded
Lupin, MountainSort5, Kilosort4 and, when verified, official KIASORT.
The pinned KIASORT defaults request 300 one-second chunks from 30 seconds.
ADR-33 Path B (`adr33_30_chunks`, `numSampleChunks=30`, MATLAB R2024b+) is
approved for the opened 16 only; the earlier 30-chunk diagnostic still cannot
count, and two fresh official KIASORT replays remain pending on
`caniko/janus#1`. A passing opened check would allow a new preregistration
only. Approval, `UNFROZEN`, four stageable verified independent sessions, and a
distinct `release_policy.kiasort.sealed_authorization` would still be required
before staging. See [CPU_RUNBOOK.md](CPU_RUNBOOK.md).

The recurring-ownership split is experimental. Synthetic tests cover
permuted rows, silent contacts and weak-event proposals on calibrated
inputs. These are regression checks, not new biological results.

## Historical evidence

The results, test counts and proposed next steps below refer to their
original protocols. ADR-32 governs current work.

Sealed v4 failed both tiers. Pooled F1 was 56.08% versus 74.16% for
seeded Lupin. Production averaged 39.99% on the three identifiable cells.
Boyden 509 had only one of 18 spikes in any output train. Kampff c14 had
99 of 102 in the union but only 49 mapped. Exclude all four sessions and
siblings from future seals. Initialization took 12.7–25.3% of wall time.
See `verification/sealed_paired_v4.json` and `verification/solver_profile_v4.json`
(protocol `e54288d`, seals `3f82dcb`, results `40c915f`).

On the eight opened cells, cross-group relabeling raised pooled F1 from
38.61% to 42.78% and precision from 46.02% to 49.37%. Fitted times and
voltage did not change. A second 5 SD matched-filter pass lost precision
and stays out. All 155 tests passed without skips. See
`verification/general_recall_diagnosis_v4.json` and
`verification/production_precision_v4.json` (solver `93730e0`).

The half-height timestamp failed all three timing checks on opened m15.
It lost ten matches and gained one. The crest control recovered three
near misses, but the protocol ruled out switching markers after scoring.
In all eight doublets with both a strict hit and a call outside 0.5 ms,
the unmatched call came first. No additional m15 study is planned.
See `verification/follower_landmark.json` (`d8f73af` protocol,
`516b87e` diagnostic, `ab33847` results).

The opened burst-follower trial failed its precision gate. On m15 it
recovered 23 of 74 spikes that had no proposal, but added 25 nonmatches.
Precision fell from 53.9% to 52.5%. The other seven recordings and all
50 control predictions were unchanged. Production stays at `5cfac5f`.
Independent review caught duplicate votes from waveform shoulders. After
the fix, all 150 tests passed without skips. Six new calls were 0.2–0.5 ms
early. See `verification/follower_trial.json`
(`5d45e6e` protocol, `4d5f301` experiment, `6b2d5fd` results).

The waveform split (`5cfac5f`) improved pooled precision from 29.9% to
60.9% on m14, m113, m57 and m108. Recall fell from 74.6% to 73.0%.
All 147 tests passed without skips. Both ring replays preserved the
event hashes. Independent code review was unavailable.

None of the three paired v3 cells passed. Exclude m15, m52 and Boyden
419_1_7 from future seals along with the six sessions in ADR-27.
On m15, 74 of the 94 spikes missed across all output trains had no
proposal even within 0.5 ms. Of those, 64 followed a mapped event within
20 ms, versus two on average after shifting the reference. The m52
average is weak but aligned. On Boyden, 73
reference spikes coincided with multiple trains. These are development
findings, not revised scores (`verification/paired_recall_v3.json`, `c0c965e`).
See `verification/sealed_paired_v3.json`, `verification/production_precision_v3.json`
and `verification/solver_profile_v3.json` (seals `7a4b90e`, results `547e4bb`).

In v2, the optional shared-transient model reported unresolved joint alternatives
(ADR-22). Provisional spatial splits improved mapped F1 on m14, m113 and
m57. Neither sealed recording passed: m108 precision/recall was 6.3%/72.2%;
m139 was 4.1%/9.4%. Both recordings are now open. See
`verification/production_precision_v2.json` and `verification/sealed_paired_v2.json`.

`production(block, varying_cross=True)` estimates remote-contact gains
from isolated spikes and keeps candidate subsets and event cost fixed.
The original 30 s calibration produced no curves. With 60 s of calibration,
collision hits on the following Montague minute rose from 230 to 308
and from 275 to 338 of 498. Both tests repeated the injected trajectory.
Predictions on m14, m113 and m57 were unchanged. Keep the option off by
default. ADR-27 freezes further work on this option.
See `verification/cross_time.json` (solver `34fafa3`, evidence `570a730`,
ADR-26). All 145 integration tests passed without skips.

On two timing jitters of the same 60 s Montague hybrid, reserving a
suppressed partner raised collision hits from 152 to 180 and from 126
to 252 of 498. Mapped precision improved and burst recall held. Of the
318 and 246 remaining misses, 303 and 204 had a scored pair that lost.
Longer fits and extra starts changed clean wins from 76 to 74 of 240
and from 104 to 102 of 217. No lower nonnegative event cost could make
the clean pair win for 387 of those 507 events on the refitted subsets.
Keep the production budget and cost. See
`verification/collision_starts.json` (benchmark `702c993`, evidence
`a7b0112`, ADR-25). All 30 focused tests passed without skips.

m14 kept 18 of 26 matches in 119 instead of 122 mapped calls (15.1%
precision). Prediction hashes for m113 and m57 did not change. No new
paired cells opened. See `verification/local_partners.json` (solver
`ad8ede5`, zero-lag API guard `ee06860`, evidence `7703ac1`, ADR-24).
The final 143 tests passed without skips.

Sparse quadratic refinement cut 60 s profile wall time from 25.48 to
18.39 s on Montague and 133.23 to 60.09 s on the dense input. Refinement
still took 50% and 30% of total time. Those profiles predate the reserved
partner trial. See `verification/collision_refinement.json` (solver
`4af0fcb`, evidence `f0e75bd`, ADR-23).

**P0-01.** The system Python 3.13.18 lacked NumPy (baseline: two import errors, one demo failure, four skips). Package checks passed, including 76 original delivery hashes. The local CPU environment passed all 61 reference tests, pip check, optional imports, readiness and the supplied-template demo (12 events, F1 1). The initial NCS blocker was resolved with GIN.

Linux x86_64, glibc 2.44, uv CPython 3.12.13 (Clang 22.1.3, matching Python headers), pip 26.3.1. NumPy OpenBLAS 0.3.30; OMP/MKL/OpenBLAS one thread, PYTHONHASHSEED=0. No GPU, remote reader or Numba fallback selected. The lock records all 54 resolved wheels including build dependencies. Local pip report: `runs/install.json`. Rebuilds can change the native wheel hash; retain the qualified wheel locally or requalify before changing the lock.

```sh
uv venv --seed --python 3.12 .venv
export CC=gcc CXX=g++
.venv/bin/python -m pip wheel --no-deps --wheel-dir runs/wheels --build-constraint constraints-research.txt -c constraints-research.txt 'https://files.pythonhosted.org/packages/source/i/isosplit5/isosplit5-0.2.3.tar.gz#sha256=583cbb38711363a3d68a0a9ca616917fd2dca7c40978e901ae1168f679d045c2' -v
.venv/bin/python -m pip download --only-binary=:all: --no-deps --dest runs/wheels --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
.venv/bin/python -m pip install -c constraints-research.txt --build-constraint constraints-research.txt --report runs/install.json -e '.[torch,io,init,dev]' runs/wheels/*.whl setuptools wheel
```

GCC/G++ 16.2.0, C++14, -O3 -fPIC -fvisibility=hidden, isolated setuptools 84.2.1, wheel 0.48.0, packaging 26.4 and pybind11 2.13.6. `isosplit5_0_2_3` wheel SHA-256 `cb9f474f627b9f38b4c38e46f9fc5681ab20e978739eeb3b68083ba603c8a82b`. Native defaults: features × samples, Fortran float64, dip 1, minimum/parcel size 10, K_init 200, first three points per split, radius factor .95, no final reassignment or refinement, 500 iterations/pass. No seed/label arguments. The parcel path bypasses random k-means. Ten fresh smoke processes returned two clusters with identical labels.

| Capability | Delivered state |
|---|---|
| CPU NumPy/SciPy additive forward rendering | Implemented and tested |
| Fractional event timing with linear interpolation | Implemented; integer center is fixed during local refinement |
| Known supplied template dictionary and supplied noise scale fitting | Implemented; no truth argument in standalone fit |
| Distinct-unit simultaneous/overlapping events | Implemented in the restricted reference |
| Masks, masked NaNs, physical segment gaps and strict fixture I/O | Implemented and regression tested |
| Per-channel scale and offset | Applied once to observed samples; raw buffers retained |
| Mechanical graph, PSD checks, translation nullspace, separate temporal penalty helpers | Implemented standalone; no motion trajectory is inferred by the demo |
| One-to-one, unit-label-independent toy evaluation | Implemented |
| Provenance and environment | CPU lock and scientific hashes. The reference demo does not resume. |
| Checked v1 conversion | Coordinate-only artifact remains isolated. Separate promotion requires verified template bytes, calibration and channel map. |
| Numerical import boundaries | AST checks implemented for present numerical modules and future module names; runtime truth-withheld replay retained; not a security sandbox |
| Gate A/B execution ordering | Operator authorized `AUTO_ADVANCE_ON_PASS`. Both passed without waiver. |
| Delivery snapshot verification | Explicit opt-in hashes implemented; normal development check tolerates legitimate edits |
| Git fixture visibility and launch workflow | Regression tested; real recording paths ignored, synthetic fixtures visible, repeated demo launches use fresh paths |
| Production v2 contracts | Segment-local clocks, strict event/unit joins, relative amplitude, versioned baseline, raw masks and hash-checked linear bank promotion with inactive rows. No prior conversion. |
| Unknown unit count/templates | Single-group provisional discovery. Pinned native PCA/ISO-SPLIT qualification passed for this build; duplicate feature rows return unsupported, zero rank and low support retain candidates. |
| PyTorch gradients | CPU float64 time, shape, baseline, relative amplitude and calibrated local displacement |
| C2 cubic B-spline renderer | Zero-extended coefficients, complete support, knot and edge curvature checked against SciPy. Linear-to-cubic approximation tested on a smooth Gaussian only. |
| Temporal AR plus full-array spatial innovation covariance | P2-05 conditional Gaussian, fixed eight-frame prefixes, measured marginals. Held-out GIN failed the whiteness screen. |
| Cross-tetrode joint-fit and early asymmetric-CCG burst proposals | P2-07 bounded history proposals and P2-06 versioned statistical neighborhoods. No inferred mechanics edges. |
| Joint template/physiology/background/motion fitting | P2-02 fixed-time waveform fit, amplitude-only recovery with shared bounded depth. No joint motion fit. |
| Split/merge/birth model selection | P2-03 bounded train reassignment, split and merge, fixed-bank seed/null competition. No unconstrained birth. |
| Stable event UUIDs, unit lineage, alternative hypotheses | Source- and segment-scoped event UUIDs, candidate partitions, parent versions and rollback traces. |
| Calibrated probability/posterior uncertainty | Conditional profile deltas and abstentions. Calibration harness only. No posterior or calibrated sorter probabilities. |
| Early Neuralynx and NWB input | Local fixtures, public GIN NCS inspection and bounded supplemental NWB read verified. |
| Full-session/Open Ephys reader hardening | Unequal coverage on synchronized NCS grids, bounded NWB and explicit Open Ephys Binary streams. Tested SpikeInterface 0.106.0. |
| NWB, Phy and Sorrel curation/export integration | NWB tables and deterministic Phy view. Sorrel 0.5.1 sealed and structural histories tested with SI 0.106.0. |
| Janus bundle CLI | `gensort-bundle` exports and validates `janus-bundle/v1` and replays curation against the original native fit. No physical refit. |
| Long-session chunking/checkpoint/resume | Bounded fixed-bank segment fitting with immutable accepted cores and validated restart. |
| GPU/high-density kernels | Bounded local proposals, optional strict float64 convolution tested on CPU only. CUDA unqualified. |
| Optional amortized encoder/learned forward | Specified; no weights or training are included |
| Live T3 Code import/session | Project configuration is documented; no live app integration test was run |

## What the included example demonstrates

The generator makes **12,000 acquired samples at 30 kHz (0.4 seconds)**, split across two segments with a **50 ms physical gap**, four channels, two supplied normalized templates and 12 events. It includes masked samples, overlapping events and a simultaneous pair. Its clock spans 0.45 seconds. The solver receives the recording, dictionary, noise scales and config; synthetic truth is used only after fitting.

Ten-second, minute-scale and full-session checks are separate from the subsecond reference verification. The example uses the same basic renderer for generating and fitting, so it is an operator consistency test, not an independent generative-model benchmark.

## Important reference restrictions

- Templates and per-channel noise scales are supplied; they are not inferred from voltage.
- The optimizer uses greedy pursuit plus conditional local amplitude/time refinement. It is not a global joint solver.
- Event amplitude is nonnegative without a configurable finite upper bound; the production model requires explicit bounds/priors.
- Reference same-unit refractory exclusion is hard. The target's soft biological prior remains future work.
- Fractional interpolation is linear with zero padding, and refinement holds integer centers fixed.
- The objective trace contains a masked weighted Gaussian residual, not the complete penalized MAP objective.
- Conditional leave-one-out evidence holds the other fitted parameters fixed. It is neither a nuisance-refitted profile score nor a probability.
- Empty/too-short/fully masked traces currently share a gain-threshold stop result; a richer insufficient-data classification is a target requirement.
- Native schema v1 uses storage-global sample indices plus segment ID; arbitrary channel mappings are unsupported and rejected. Production adapters need stable source channel IDs.
- The new event migration validates event centers and clock equivalence. It does not validate waveform support/masks, inspect a template bank or turn the v1 amplitude gauge into the production baseline-relative amplitude.
- The public voltage inspection below does not establish biological identity, real-data sorting accuracy, 3D geometry recovery, posterior calibration, causal streaming or real-time performance.

## Gate A evidence — Branch A, no waiver

The original `verification/REPORT.md` covers the supplied-template reference only.
Local changes: `e00a1ec` locks the CPU environment; `eaa0611` adds the v2 core,
reader and discovery modules, tests and native qualification. The supplied
bundle arrived untracked in Janus. Its in-place changes (launch, legacy
promotion, state and status) are part of this workspace, not a standalone Git release.

Commands from the sorter directory (use fresh output names on replay):

```sh
python3 scripts/task.py doctor
python3 scripts/task.py test
python3 scripts/task.py check
python3 scripts/task_readiness.py
python3 scripts/task.py readiness
.venv/bin/python -m pip check
.venv/bin/python scripts/verify_native_initializer.py --repeats 10 --output runs/native-initializer-smoke.json
.venv/bin/python scripts/qualify.py
.venv/bin/python scripts/gate_a.py --output runs/gate-a-review
.venv/bin/python scripts/verify_reference.py --output runs/gate-a-replay
```

The 73 tests cover the reference and new contracts. The CPU double spline
matched SciPy at knots, joins and ±1e-7 samples to 2.23e-16 or better through
second order. Central differences on masked overlapping events:

| Step | Max absolute gradient error (time, relative amplitude, baseline, coefficient) | Timing curvature error |
|---:|---:|---:|
| 1e-2 | 1.580e-5 | 1.641e-5 |
| 1e-3 | 1.580e-7 | 1.642e-7 |
| 1e-4 | 1.580e-9 | 1.304e-8 |
| 1e-5 | 1.755e-11 | 8.141e-7 |
| 1e-6 | 6.105e-11 | 1.750e-5 |

`verification/gate_a_native.json` records exact worker, settings and C-order array hashes.
Ten fresh processes, including reversed-to-canonical permutations, agreed. A
layout optimization changed floating-point reductions; requiring C-contiguous
training rows restored the original fingerprints. Native input is transposed
to Fortran layout. Duplicate scores fail closed without losing multiplicity.

`verification/gate_a_development.json` preserves the first failed Gaussian run
(one cluster, F1 0.5085). P1-v2 stops before a >10× eigenvalue drop to avoid
whitening a long noise tail into the clustering coordinates. Secondary peaks
from one same-polarity excursion are retained but excluded from training.
`verification/gate_a_benchmark.json` records the frozen settings, hashes,
waveform peaks, ISIs, CCGs, candidate dispositions, residuals and resources.
Separate processes received voltage only; no templates, labels or unit counts.
Each four-second clip was its own adaptation set, not held-out voltage.

| Analytic generator | Seed | Proposals (units/events) | Micro F1 at 0.2 ms | Mean absolute timing error |
|---|---:|---:|---:|---:|
| Gaussian | 1709 | 2 / 380 | 1.0000 | 0.336 samples |
| Gaussian, new seed | 4751 | 2 / 381 | 0.9987 | 0.326 samples |
| Lorentzian | 2311 | 3 / 381 | 0.9987 | 0.270 samples |
| Lorentzian, new seed | 5417 | 3 / 380 | 1.0000 | 0.266 samples |
| Noise | 3037 | 0 / 0 | undefined | — |
| Two identical sources | 3761 | 1 / 380 | 0.5132 | 0.319 samples |

All six matched on replay and under evaluation-label permutation. The identical
control recovered a waveform class, not two identities. Easy controls are
high-SNR, well separated, with fixed geometry. No biological validation,
overlap refinement, calibrated posterior or generalization to other families.
Residuals are in-sample diagnostics. Same-contact collisions may be missed.

Synthetic NCS: valid prefixes yielded 6, 3 and 3 frames across a gap and reset;
the detached [3,0] read produced [[8,2],[12,3],[16,4]] µV. A separate generated
four-channel 20 kHz CLI check read 102400 + 97600 frames across a 100 ms gap.
PyNWB validation and detached NWB [31,808] read yielded [[17,1],[29,3]] µV;
explicit times split 3 + 3. None of these fixtures satisfies Gate A.

**Supplemental only — no waiver.** The operator selected `AUTO_ADVANCE_ON_PASS`
and classified [Gillespie et al. (2021)](https://doi.org/10.48324/dandi.000115/0.210914.1732)
as supplemental. This NWB cannot verify lab NCS headers, scaling or clock handling.
This decision applies only to the NWB recording.

`verification/dandi_supplement.json` records the pinned asset, command and
two identical fresh-process reports. Each read fetched 9,696,085 bytes of a
147,712,111,445-byte file. Electrode IDs 0–3, group 0: 300,000 frames over
10 seconds, 1 µV/count, zero offset. Explicit intervals ranged from 33.140
to 33.617 µs, with no reset or gap above 50 µs. The detached raw samples
had channel MADs of 116, 115, 120 and 119 µV. The lag-one moments describe
raw voltage, not isolated noise. No regularization of the clock, fit or
truth comparison. Recording bytes stay in ignored `runs/` directories.

**GIN, 2026-12-13.** Under the operator's Branch A authorization, Gate A
advanced on inspection, not successful real unit recovery. The [Cheetah 5.7.4 data](https://gin.g-node.org/NeuralEnsemble/ephy_testing_data/src/master/neuralynx/Cheetah_v5.7.4)
contain 43.594875 acquired seconds across four segments. CSC1/2/4/5 map to
AD channels 0/1/3/4 at 32 kHz. CSC3 had rail samples. Stored polarity was
preserved (`InputInverted True`), at 0.030517578125 µV/count. Reference,
physical geometry and common tetrode membership remain unverified.

Two fresh processes agreed on all scientific outputs for the first 10 s.
Of 168 detections, 126 eligible contacts shared 94 sample centers. Identical
multichannel snippets triggered `unsupported_initializer: duplicate_scores`.
All candidates remain available. No units, spike-removed residual or real
accuracy estimate resulted. The preliminary AR(1) hit its 0.95 bound on
every channel. See `verification/gate_a_gin_check.json` for gaps, provenance,
hashes and commands. The four binaries remain ignored.

Replay with the selected paths, IDs and a fresh output directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  .venv/bin/python scripts/discover.py --ncs "$CH1" "$CH2" "$CH3" "$CH4" \
  --clock "$CLOCK_ID" --group "$GROUP_ID" --output runs/ncs-review
```

The operator authorized conditional advancement, not a manual review of this packet.

## v1.2 boundaries

The proposed production schema requires both segment-local timing and the relative-amplitude/unit-baseline gauge during P0-02. A reference-only migrated event table retaining `amplitude_uv` is not a production-v2 result. The ordinary package check validates metadata, not the contents of private recordings or deliberately invalid reader fixtures.

Gate A used actual local NCS files. No public NWB substitution or waiver was needed.

`scripts/qualify.py` records feature, basis and canonical label hashes. Native labels are proposals, not biological truth. No fallback or other build has been qualified.

## P2-05 — conditional noise

`verification/p205.json` records two matching CPU runs. Full AR(4) scored
1.51846 nats/scalar on withheld stationary data. Maximum lag error was
0.0228. The lagged shared control and withheld GIN failed adequacy (GIN
0.4373 against 0.08). Keep subsequent scores uncalibrated. The GIN block
partition is an ablation, not an anatomical claim.

## P2-01 — overlap refinement

`verification/p201.json` records joint amplitude/time fits and null and
leave-out alternatives. With supplied seeds and a fixed bank, 12/12 pulses
survived each injection. Median absolute timing error was 0.0174 samples
on stationary noise and 0.0317 on GIN. Not a blind detection benchmark.

## P2-07 — history proposals

`verification/p207.json` retains the split-burst and coupled-distinct
alternatives. Both passed the proposal screen. An observation gap reset
the first follower's history. A proposal does not authorize a merge.

## P2-02 — waveform and attenuation

The locked-overlap experiment (`verification/p202.json`) could not
identify depth: the follower and neighbor always coincide at a fixed lag
(two independent rows for three effects). The second run (`p202v2.json`)
also exposed a wrong full-recovery assumption. With an 8 ms recovery time,
the leader still has exp(-2) of its previous state after 16 ms. For a
steady 0.65 ratio the expected depth is 0.675, not 0.577.

`p202v3.json` records both original controls and the fresh exponential
case: depth 0.580 for 0.577 injected. Fewer than four isolated followers
freezes depth at zero and marks it unsupported. The fit preserves the
unit-grid and median-log gauges. Training residual cannot decide identity.

## P2-04 — restricted nuisance alternatives

`verification/p204.json` records a 0.01585 µV error on slow drift. The
excluded 3 µV injection changed the fitted background by zero. The
common sinusoid plus offsets fits only the development segment. The
normalized Student alternative uses observed scale marginals; neither
model estimates SWRs or establishes physiological specificity.

## P2-06 — cross-group competition

`verification/p206.json` records bidirectional triggers, first-difference
correlations, lag controls and competing fits. The shared model beat the
distinct model by 53 nats on the positive withheld segment. Perfect
synchrony, common reference and offset collisions did not justify shared
identity. Two independent witness channels supplied triggers outside
the eight scored channels. This is conditional prediction, not a blind
array benchmark.

## P2-03 and Gate B

The operator authorized advancement on passing criteria, not a manual
review. `verification/gate_b_packet.json` indexes commands, hashes and
failed attempts. Six blind transfers improved prediction of the fourth
channel, both overall and during overlaps. Four separate witness-triggered
tests favored burst merges but not coupled-cell merges. The cross-group
test retained one shared source and rejected all three false merges.

The broadband AR0 block model dropped two injections. Subtracting a
49-sample Hann average from voltage and templates retained all 12 in
each GIN comparison, including the second window. The noise screen still
failed on GIN. Scores are uncalibrated. No real unit identity was verified.

## P3-01 — anchored translation

`verification/p301.json` reports 0.106 µm RMS error on a calibrated
synthetic one-axis field. The initial displacement is zero. The stationary
case retained fixed geometry. A two-axis trial had observational rank
6/12 despite a full-rank prior. No GIN geometry or absolute pose inferred.

## P3-02 — restricted mechanics

The synthetic two-body graph has two translation null modes per axis.
Rigid components and unsupported edges are rejected. The same quadratic
trajectory on uniform and irregular breaks yielded 0.9 spatial and
4/3 velocity quadratic forms (`verification/p302.json`). The weights
are regularizers, not measured stiffness. The competition criteria are
frozen in `configs/motion_competition.json`.

## P3-03 — capability decision

Keep fixed geometry for recordings without calibrated fields. On two
independently simulated repeats, relative RMS errors were 0.092–0.107 µm
for translation and 0.114–0.120 µm for bending. These results condition
on known event drive. The gain-confounded fit changed by at least 4 µm
across alternatives and failed identification. Flat fields and stationary
controls kept zero motion. The step test assumes a declared break, not
automatic change detection. Commands and full grid: `verification/p303.json`.

## P4-01 — segment ownership and recovery

`verification/p401.json` records identical event hashes on four schedules.
All 11 synthetic events were recovered with at most 0.091 sample timing
error. The largest read was 1,408 frames. Restart checks the ingest digest,
clock, dictionary, noise, budgets and prior window bytes. A segment break
does not imply identity continuity. Oversized components fail explicitly.

## P4-02 — conditional scores

`verification/p402.json` retains nine joint assignments for two candidate
times and two units, explicit abstentions, and the reference draw bank.
On one synthetic observed cell the candidate unmatched rate averaged
4.935% under independent membership draws. This is uncertainty in the
reference, not calibrated detection confidence or population evidence.

## P4-03 — session readers

The GIN scan read 1,395,036 frames in 44 windows across four segments.
Both Open Ephys fixtures split at a gap and a reset. The pinned extractor
returned memory-mapped clocks and the same calibrated windows as the
direct reader. Each stream has its own clock until independently linked.
Range access remains limited to the bounded supplemental path.
See `verification/p403.json`.

## P4-04 — NWB export

`verification/p404.json` records the reopened custom tables. Standard
Units carry selected times and observation intervals. Alternatives,
unresolved records and source hashes remain separate. The round trip
retained fractional times across two series, distinct gains and offsets,
and per-contact exclusions. Export requires a common reference clock.

## P4-05 — curation

The initial replay failed because a sealed save still labeled an emptied
merge source. The importer now keeps that ID separate from active units.
`verification/p405.json` records actual label, merge, split, merge-then-split
and repeated-split operations. Standalone and sealed histories preserved
the same event partition, including two events at one integer sample.
This Phy/Sorrel path does not support notes or rescue edits. The isolated Linux
wheel is pinned in `requirements-sorrel-linux-x86_64.txt`, not the unrelated
`sorrel` package. The separate Janus bundle importer supports notes and
topological edits. Physical requests are rejected or explicitly deferred.

## P4-06 — independent evaluation, biological validation pending

The fixed synthetic protocol in `configs/independent_eval.json` uses
unlabeled within-recording adaptation. At 0.2 ms the refined collision F1
was 1.000 on seed 50287 and 0.503 on 79631. The simple threshold baseline
scored 1.000 on both. The second refined fit produced four units for two
sources. A better objective did not establish identity. Both noise controls
were empty. No model selection or retuning used these labels.

`verification/p406.json` retains the 1,000-draw independent-membership
banks, per-draw counts and hard comparator. The observed-cell experiment
is synthetic, not a paired biological validation or study replication.
The operator's linear-track/sleep session was unavailable.

## P4-07 — local CPU engineering prototype

Follow `CPU_RUNBOOK.md` for the fresh environment and recovery commands.
The synthetic two-segment session replayed 540 events, including restart.
GIN returned `incomplete_abstentions`: two unsupported segments and no
selected events on the other two. This release has no biological accuracy
claim. No package was published.

## P5-01 — bounded dense fitting

The first duration-extension check detected a timing difference below
one billionth of a sample. Fixed proposal tiles removed it. With 32
channels and a supplied four-unit bank, the longer profile recovered
32/32 events, reading at most 2,432 frames. RSS reached 635,328 KiB.
Memory scales with channel count times window length, covariance size
and bounded component support. Output bytes grow with events. The timing
includes reads and writes but not discovery (`verification/p501v2.json`).

## P5-02 — optional projection backend

The CPU convolution and SciPy reference matched all eight identities.
Maximum differences were 7.11e-15 samples and 2.23e-16 relative amplitude
against absolute tolerances of 1e-6. Each backend replayed exactly across
processes, not across kernels. The short run shows no reliable speedup.
Strict deterministic mode is required. Select `reference` explicitly if
the requested kernel is unavailable (`verification/p502.json`).

## P5-03 — synthetic dense coverage

The known-bank solver recovered 40/40 isolated pulses on three fixed
layouts (64 contacts on one or two shanks, 32 on four). Shuffling channel
order preserved every ID. It missed half the pulses with weak overlapping
followers and a mismatched waveform. The first run peaked at 635,328 KiB.
The per-layout timings and errors in `verification/p503.json` cover short
clips, not discovery, motion or qualification of commercial probes.

## Optional research admission

P6-01 is blocked. Existing tests are exposed, not independent training,
calibration or sealed evaluation splits. No profile justifies an encoder
yet. The solver's independent misses and GIN abstentions rule out treating
its output as truth. P6-02 through P6-04 and P7-01 depend on that work.

P7-02 is independent. A 128-frame tile already takes 6.4 ms to acquire
at 20 kHz. `verification/optional_admission.json` defines a separate
5 ms proposal experiment, not an online replacement for offline sorting.

## P7-02 — causal replay only

The fixed single-unit filter emitted 82 proposals for 89 injections in
1.6 seconds of paced synthetic acquisition. All 82 matched within one
sample. The offline proposal count and hit count were the same. Neither
replay missed the 5 ms deadline. The worse p99 was 2.252 ms. That timing
includes packet fill and scheduling, not live device transport.

The separate unpaced replay processed 1,280,000 frames in 40 repeated
cycles. Each cycle produced 82 proposals. Persistent arrays used 2,528
bytes. These are immutable provisional events, not final assignments.
Use offline inference for joint fitting (`verification/p702.json`).
No further task is eligible without addressing the P6-01 conditions.

## Continuance — collision timing

The original solver picked a delayed rebound as the template origin.
Aligning to the triggering contact before clustering recovered 252/252
events on 79631 and all five new collision clips at 0.2 ms. Noise produced
no events. Identical units stayed unresolved. Burst amplitude classes
still split, and deep attenuation still lost events. See ADR-17 and
`verification/collision_hardening.json`.

## Continuance — real recordings

The 126 GIN triggers represented 94 acquisition windows. Sharing windows
removed duplicate scores without changing the PCA or jittering ties.
The offline spike-band profile retained 732 events across three GIN
segments. Segment zero still lacked a supported bank. DANDI 000115
Montague-04 yielded 352 events on one tetrode and 1,625 on both together.
All fits failed the noise screen. These counts do not validate identities.
GIN hybrid collision recall was only 2/78. See the failed native-grid
pilot and the decimated profile in `verification/real_data_qualification.json`.

## Continuance — weak dense overlaps

The old proposal rule rejected amplitudes below the feasible interval
before comparing a boundary fit with the null. The marginal AR0 proposal
keeps the seven-sigma screen and charges the same 12-nat event cost.
Recovery on the original layouts rose from 20/40 to 37/40. All 17 extra
events hit the amplitude floor. Noise added no events and the stationary
control retained 51/51. `verification/dense_overlap_curve.json` reports
the shared-contact timing bins, including misses at low SNR.

## Continuance — sealed comparison

Two independent CPU prediction runs agreed before opening the paired
reference. On SpikeForest English m26 cell 2 the explicit solver matched
one of 354 spikes at 0.2 ms. MountainSort5 matched none. Neither method
recovered the cell. The remaining extracellular events have no exhaustive
labels. The same methods averaged 1.000 and 0.857 micro F1 on five new
synthetic collision clips. This gap rules out a biological accuracy claim.
See `verification/comparator_benchmark.json`.

## Continuance — admission decision

Initialization, alignment and proposal generation consumed 4.11% of
GIN wall time, 3.98% on Montague and 9.48% on the dense Kampff array.
Refinement consumed 83.20%, 71.20% and 56.88%. Even free initialization
alone would yield at most 1.105× on these runs. The timing includes
local I/O, limited shadow burst updates and uncertainty profiles. Motion
remained fixed. `verification/solver_profile.json` gives the stage budgets.

The solver is not a suitable teacher. Burst identity splits, missed
hybrid collisions, failed whiteness screens and poor paired recovery
outweigh the easy synthetic results. Audit reference alignment and noise
on development recordings before testing new paired subjects. Public
metadata suggests additional animals in DANDI 000115 and 000618, not
validated splits. `verification/public_inventory.json` records exposures.

## Explicit solver — development diagnostics

The m26 reference-triggered average peaks 133 µs before the timestamp
on its strongest channel in both halves. Its peak is only 1.49 robust
SD, versus 0.23 in the shifted control. No reference times were moved.
Increasing AR order from 4 to 8 lowered held-voltage loss on both GIN
and Montague, but cross-lag errors remained above 0.08. All five orders
failed the screen. Keep the AR(4) comparison and report uncalibrated
scores. See `verification/development_audit.json`.

The explicit fitter now checks for leader/follower splits and repeated
compound templates before matched filtering. This changes the proposal
bank, not the original discovery record. A better late-window fit and a
smaller penalized model are required for shared burst proposals. Neither
the CCG nor this screen establishes shared biological identity.

On the original injections the solver recovered 78/78 collision events
in each source. Across three other windows per source it recovered
234/234 on GIN and 216/234 on Montague. The five fresh synthetic burst
cases reached F1 1.0, but deep alternating attenuation still scored 0.667.
See `verification/identity_followup.json` for false positives and misses.

Complete small components now reuse the Gram matrix of shifted whitened
cubic coefficients. PyTorch autograd remains the reference and the path
for larger components. On 64 sampled components the optimizers agreed on
every selected ID and time. See `verification/refinement_followup.json`.

## Paired follow-up — P6 remains blocked

Commit `3a50514` froze the first 30 s of English m57, all 32 channels,
and the 0.2 ms tolerance. Two independent prediction runs agreed before
the evaluator read the reference. The solver matched 2/104 spikes
(mapped F1 0.032). MountainSort5 matched 91/104 (0.758). This tests
one observed cell, not population precision. Treat the entire m57 session
as exposed. The source does not establish animal-disjoint splits.

The solver rejected 6,045 of 6,274 proposals and truncated 189 component
searches. These counts do not identify which step lost the cell. Trace
candidate survival on development recordings before testing any new
session. Even free initialization would yield at most 1.19× on the
profiled workloads. See `verification/m57_result.json` and
`verification/optional_admission.json`. No P6 work started.

## Proposal and support audit

The classic replay reproduced m57 byte for byte. Of 104 reference spikes,
100 had a trigger nearby, 96 had a clustered event, eight had a matched
proposal and two survived refinement. These are separate coverage counts
within 0.2 ms, not identity matches or disjoint causes of loss.

Commit `2423303` kept the classic default. Matching in AR4 innovation
coordinates and adding sparse alternatives raised mapped F1 on the two
Montague injection runs from 0.493–0.548 to 0.959–0.963 and on Kampff
from 0.589–0.597 to 0.962–0.966. Each pair reused one three-second
background with different pulse jitter. Neither measures real-cell accuracy.

Only the overlap experiment recovered both synthetic cross-group boundary
runs without extra events. The indistinguishable controls produced one
unresolved train each. White noise, shared Gaussian noise and common
transients produced no events with either experimental proposal method.
Overlap remained unstable on Montague (0.535 vs 0.985). All 11 development
outputs matched across processes. `verification/neighborhood_pilot.json`
and `verification/neighborhood_split.json` retain the failed variants.

Rotating into the clean training eigenbasis before AR8 lowered held-voltage
NLL on GIN, Montague and Kampff. All three still failed the innovation
screen. Scores remain uncalibrated. See `verification/m57_cascade.json`
and `verification/neighborhood_development.json`.

## Frozen paired comparison — P6 NO-GO

The two 30-second DANDI 000618 recordings each had one reference cell.
Both prediction pairs matched byte for byte before scoring. Two separate
score runs also agreed. Counts below are matches within 0.2 ms. F1 uses
only the mapped train, not every detected event in the recording.

| Method | m14 hits / 26 | F1 | m113 hits / 100 | F1 |
|---|---:|---:|---:|---:|
| Classic | 5 | 0.025 | 4 | 0.035 |
| Innovation plus sparse search (primary) | 11 | 0.078 | 27 | 0.247 |
| Overlap (experimental) | 19 | 0.096 | 78 | 0.517 |
| MountainSort5 | 6 | 0.047 | 45 | 0.423 |

Overlap matched only 19 of 371 events in the m14 train and 78 of 202 in
the m113 train. Do not select a method per recording or use these trains
as teacher labels. Exclude both sessions and siblings from future tests.
The source does not establish animal-disjoint splits. The earlier 1.19×
speedup ceiling applies to classic profiles, not these experiments.

See `verification/paired_range_protocol.json`, `verification/paired_range_seals.json`
and `verification/paired_range_result.json`.
No encoder training, P6-01 work or gate changes.

## Do the mapped trains mix sources?

The four mapped trains did not support a conclusion. The smaller proposed
subgroup on m14 had only two or three training events. On m113 the whole
training window had just 32 or 23 events. The screen requires at least
20 events per subgroup. We kept that requirement and made no identity changes.

We also refit trains on individual four-channel groups using the first
10 seconds. A two-state waveform model predicted separate contacts better
than a single-state model and shifted controls in both later windows for
8 of 13 m14 trains. Five still did so after excluding events within 2 ms
of another event. On m113, four trains lacked support and one failed to
replicate. The best timing overlap with any previously mapped train was
only 0.111 Jaccard, so these results cannot explain its low precision.

The screen detected all five simulated mixtures. None of 30 controls
triggered it, including five noise runs without enough events. Shifting
only the later observer voltage by 100 ms removed both contrasts in the
tested m14 group without changing the witness event hashes.

P6 remains blocked. Longer recordings and stable train correspondence
are needed to distinguish source mixing from drift or correlated noise.
Commands, scores and replay hashes: `verification/train_mixing.json`.

## Longer recordings — P6 still blocked

We extended m14 and m113 to 90 seconds each without opening new reference
labels. We estimated templates from the first 30 seconds and tested them
on the next two 30-second windows. Of 62 trains across two methods, 41 had
enough events to estimate templates from each half of the first window.
The estimates agreed in both later windows for 29 trains. Only three also
matched the original predictions in both halves. None of those three was
among the four previously mapped trains.

For three of the four mapped trains, a discrete waveform state helped
predict nearby channels against the simpler model. Once the model allowed
continuous spatial variation, adding the state worsened both later
predictions for all four. No stable train passed the adjusted test both
before and after removing events within 2 ms of another proposal.

The adjusted test detected five of five simulated mixtures and flagged
none of the smooth rotations or randomized observer signs. Noise alone
did not supply enough events to test. These results do not establish cell
identity or rule out drift, overlap or correlated noise.

No splits or training. Next, compare four-channel proposals with the
original full-probe competition to locate the loss of correspondence.
Commands, controls, rejected run and replay hashes: `verification/long_mixing.json`.

## Where four-channel predictions diverge

The replay reproduced all 34,183 full-probe proposals on the original
30 seconds of m14 and m113. The two mapped innovation trains diverged
before refinement. With the original template restricted to its four
contacts, restoring joint scoring across 32 contacts reproduced both
seed sets. The four-channel noise model alone did not.

On the mapped m14 overlap train, 437 of 1,002 opposite-half proposals had
no one-to-one match to a full-probe seed. Another 468 matched seeds that
refinement rejected. On m113 overlap those counts were 133 and 2 out of
168. The same explanation does not fit every recording.

Removing competing origins changed 382 of 1,488 decisions in 368 sampled
neighborhoods. The sample excluded chains larger than eight seeds. Retaining
more events can duplicate a single pulse. Neither agreement nor disagreement
with previous predictions establishes biological accuracy.

P6 remains blocked. Next, freeze the full bank and compare joint and
marginal whitening on the two later windows. No new reference labels,
unit splits or training. See `verification/probe_competition.json`.

## Frozen whitening on later voltage — P6 still blocked

We reproduced all 34,183 original proposals, then froze the templates and
noise estimates from the first 30 seconds. On the next two 30-second
windows of m14 and m113, joint whitening gave lower conditional negative
log likelihood than whitening each quartet separately in all eight
comparisons. Neither model passed the noise checks on unsorted voltage.

With the same duplicate suppression geometry, the two methods shared
39,403 proposals within 0.2 ms (0.426 Jaccard). Changing only the
refinement metric changed which events survived in 30 of 222 sampled
pairs from the joint proposals and 28 of 226 from the marginal proposals.
Larger chains were not tested. Agreement does not establish accuracy.

In the fixed-template control at 0.85 noise correlation, joint whitening
missed all 1,014 simultaneous synthetic events. Separate whitening found
all of them. In a noiseless example the joint gain was 0.148, below the
0.25 floor. Refinement cannot recover an event it never receives.

No change to the sorter or unit identities. Next, test a bounded union of
the two proposal sets on fresh controls while keeping joint refinement
fixed. Commands, controls and hashes: `verification/held_whitening.json`.

## Bounded proposal union rejected — P6 still blocked

We kept joint refinement fixed and compared joint, marginal and pooled
proposals on 180 synthetic windows from five fresh seeds. At 0.85 noise
correlation the bounded union recovered 120/120 synchronous events versus
32/120 for joint proposals. It also reported 240 false events on two
shared-transient controls versus zero for joint proposals. Across all
correlations the union recovered 366 more events but added 248 false
events. All three methods recovered all 360 isolated events and reported
none in 2.56 seconds of noise-only windows.

Removing the transient on the six contacts outside template support left
all 240 false assignments and integer centers unchanged. In this fixed
bank those contacts contribute the same cost with and without a spike.
The model has no competing explanation for a shared transient.

No production change or training. Next, test a shared-transient model
against genuine synchrony on fresh controls with the same false-event
rule. Protocol, commands, results and hashes: `verification/proposal_union_protocol.json`
and `verification/proposal_union.json`.

## Shared-transient competition — development only, P6 blocked

We kept the raw union candidates and let the same voltage appear on all
eight contacts, with or without spikes. At 0.85 noise correlation this
recovered 120/120 synchronous events versus 33/120 for joint proposals.
No stratum had more false positives or misses than the joint baseline
across 60 comparisons on five fresh seeds.

The model rejected all 1,080 false union events on the three equal-loading
controls. Unequal gains and a one-sample delay still produced 233 false
events. When a shared pulse canceled part of a synchronous pair, only
10/360 events reached refinement. All ten survived.

Detecting on channel differences recovered all 360 events under cancellation
but failed seven comparisons. In a separate check, pulses on the two active
contacts and inverted pulses on the other six gave identical differences
up to rounding. That detector reported 360 events in both cases.

No production change or training. Next, estimate gain and delay uncertainty
on separate calibration transients and test fresh controls. Leave cases
unresolved when voltage cannot distinguish the explanations.
Protocol and results: `verification/shared_transient_protocol.json` and
`verification/shared_transient.json`.

## Pickup calibration rejected — P6 still blocked

Separate pilot pulses identified all 60 simulated contact delays. Mean
absolute gain error was 0.056. Half the uncertainty sets still allowed
more than one delay. The five independent seeds share draws across
conditions, so these fits do not establish coverage on real recordings.

The calibrated point fit and the conservative screen both eliminated the
672 false spikes from the equal-loading model on gain-skew and group-delay
controls. But the screen missed more spikes than the joint baseline in
15 of 132 comparisons. Under cancellation it recovered only 127/720.
All 384 remaining false events occurred after the simulated response
drifted away from calibration.

The screen withheld 705 matched and 531 unmatched point events. Of the
matched events, 325 passed their own deletion check but had an uncertain
neighbor. Neither variant advances. Next, compare a bounded local subset
refit against rejecting the entire overlap on fresh controls. No production
change or training. Protocol and results: `verification/calibrated_transient_protocol.json`
and `verification/calibrated_transient.json`.

## Bounded overlap refit rejected — P6 still blocked

We refit only events that passed their own deletion check but had an
uncertain neighbor. Of 400 candidates, two dropped out during refitting
and 46 failed the second screen. The remaining 352 added 226 matches and
126 false events compared with withholding the whole overlap. All added
false events occurred under drift. The refit still missed more events
than joint proposals in 12 of 132 comparisons.

With one shared pulse and no spikes, changing the two active contact gains
from 1 to 1.5 and 1.125 produced exactly the same voltage as two synchronous
spikes with unchanged gains. The stale pilot led the refit to accept one
event in both cases. A separate pilot measured at the changed gains removed
the false event in this example.

No production change or training. Next, test independent time-local pilot
measurements on fresh drift and cancellation controls. Keep the same vetoes.
Protocol and results: `verification/subset_refit_protocol.json` and
`verification/subset_refit.json`.

## Pre-window recalibration rejected — P6 still blocked

The monitor detected all 60 simulated changes that occurred before the
calibration pulses. Recalibration removed 544 false spikes but increased
misses from 76 to 148 out of 720 reference spikes. Moving the change after
the pulses while keeping the same recorded voltage produced no alarms.
All 544 false spikes remained, including 486 in windows with no spikes.

Across the 660 primary windows, recalibrating on alarm recovered 9,525 of
10,800 events with no false spikes. It still missed more events than joint
proposals in 13 of 132 comparisons and more than whole-overlap abstention
in one. The 60 paired timing controls count separately.

No production change or training. Next, test independent pulses before and
after each window. Include changes that revert between measurements, keep
both vetoes and report acquisition cost. Protocol and results:
`verification/local_pilot_protocol.json` and `verification/local_pilot.json`.

## Calibration before and after the window rejected — P6 still blocked

The two measurements disagreed on all 60 persistent changes. Requiring
spikes to survive both calibrations eliminated 444 false spikes but cut
recovery from 612 to 142 of 720 reference spikes. When the change reversed
before the second measurement, the sorter reported 757 false spikes.
In a separate example, a transient gain change without spikes produced
exactly the same voltage and calibration readings as a synchronous pair.

The bracket recovered 9,511 of 10,800 events with no false spikes on the
660 primary windows. It missed more events than joint proposals in 18 of
132 comparisons and more than whole-overlap abstention in nine. The 180
paired timing controls count separately. The extra pulses cost 35.2 ms per
170.67 ms of useful voltage, excluding settling and computation.

No production change or training. Next, test whether the reference
contacts carry enough signal outside candidate spikes to estimate pickup
during the recording. Keep unsupported cases in the miss counts.
Protocol and results: `verification/bracket_pilot_protocol.json` and
`verification/bracket_pilot.json`.

## Estimating pickup between spikes rejected — P6 still blocked

The estimator used reference contacts outside every candidate interval.
None of the 660 primary windows supported estimates on both active contacts.
The sorter withheld all proposals and missed all 10,800 reference spikes.

With continuous simulated pickup, it recovered 2,080 of 2,160 spikes with
no false events. But when gain and delay changed only during artifacts,
the estimates covered both contacts between artifacts in all 60 windows
and neither delay was correct during the artifacts. All 815 false spikes
fell inside those intervals, including 734 in windows without injections.
No sample from the changed intervals entered the transfer estimate.

No production change or training. Next, use a separate reference contact
inside candidate intervals to compare a local artifact against no pickup.
Count misses where the observations cannot distinguish the two explanations.
Protocol and results: `verification/witness_transfer_protocol.json` and
`verification/witness_transfer.json`.

## Reference test during spikes rejected — P6 still blocked

The first run included reference energy in the optimizer's stopping test.
Removing the six reference coordinates from the raw fit made all 60 paired
fits identical on five fresh seeds. Both runs remain archived.

On the 660 primary clips, the corrected rule matched 8,289 of 10,800 spikes,
reported 31 false spikes and missed 2,511. Whole-overlap screening missed
1,485. When pickup changed only during artifacts, testing during rather than
between spikes cut false calls from 817 to 36 but cut matches from 625 to
265 of 720. Incomplete reference pickup caused 1,428 false calls.

The same noisy voltage can represent 720 spikes or only an artifact.
The rule withheld all 720 and counted them as misses. Even without requiring
abstention, matching both comparators requires at least 586 calls for the
spike interpretation and at most 205 for the artifact interpretation.
No deterministic voltage-only rule can meet both limits. Keep the vetoes.
No production changes or training.

Evidence: `verification/interval_reference.json`,
`verification/interval_reference_v2_protocol.json` and
`verification/interval_reference_v2.json`.

## Simulated pickup monitors rejected — P6 still blocked

The GIN channels name a common headstage reference. Neither the pinned
bundle nor the other inspected recordings document a separate monitor of
pickup at each active contact. This experiment simulated two such sensors.

With synchronized, gain-matched monitors, the sorter recovered all 720
previously ambiguous injections and made no calls on the corresponding
artifact-only clips. Moving the monitors upstream made the observations
identical again: 324 matches under one interpretation, 324 false calls
under the other. A one-sample delay produced 594 false calls.

Across 660 primary clips the sorter matched 10,514 of 10,800 spikes without
false calls. All 286 misses occurred before refinement. It missed more
spikes than each comparator in seven of 132 comparisons. The synthetic
result does not establish that the required sensors exist or work on real
recordings. No production changes, waiver or training.

Evidence: `verification/paired_monitor_protocol.json` and
`verification/paired_monitor.json`.

## Shared reference on real voltage — P6 still blocked

The public recording search found a shared reference in DANDI 002092, not
a verified pickup-only sensor for each active site. We tested all 16 files
on three contacts per file. These recordings are now development data.

Subtracting the reference at unit gain increased spike-band energy in 37
of 48 late windows. In 32, its amplitude alone guaranteed an increase:
the reference norm exceeded twice the target norm. After fitting gain and
delay on the first window, energy fell in 45 of 48 adjacent windows but
only 32 of 48 late windows. Lower energy does not show that the removed
signal was an artifact rather than neural activity.

No sorter change or training. Evidence: `verification/reference_catalog.json`,
`verification/reference_audit_protocol.json` and `verification/reference_audit.json`.

## Shared-reference pulse recovery — P6 still blocked

We added the same 5,760 pulses to 32 real DANDI 002092 windows per
condition. The fixed proposal bank matched 1,366 without subtraction.
Fitted subtraction matched 1,800 when the reference contained no added
pulses, 1,415 with a half-strength copy and 1,127 with an equal copy.

The equal copy cost 721 matches and added 48 relative to the first
condition. Of the 721 losses, 713 occurred where subtraction had lowered
energy on the unmodified recording. Inverted pulses added only to the
reference produced 532 new coincidences on unchanged target traces.

These are simulated changes to recorded voltage, not measurements of
neural leakage or biological accuracy. No production change or training.
See `verification/reference_hybrid_protocol.json` and
`verification/reference_hybrid.json`.

## Paired timing and reference rejection — P6 still blocked

In DANDI 002092, none of 145 measured laser starts and only 7 of 270
derived starts fell inside the declared wideband intervals. Treating the
fragment ticks as segment-relative would place all 415 starts in range.
We did not apply that shift. Event alignment needs confirmation from the
source acquisition or a corrected export. The earlier comparisons used
only the common wideband clock.

On four separate SpikeForest English recordings, we fitted a reference
from the other contacts without using spike times. Subtraction lowered RMS
on all 100 contacts in both later windows. Of 77 contacts with reproducible
spike-locked voltage, 21 had a weaker normalized signal after subtraction.
On 18 others the statistic rose even though the residual projected
negatively onto the original waveform in both directions. These contacts
are not independent cells. This test cannot measure WB01 leakage.

We preserved the first evaluation after an independent recount found 188
half-frame rounding errors. Rescoring the same forecasts on integer ADC
ticks reduced the delayed-control flags from nine to one. No solver
change or training. See `verification/paired_rejection_v1.json` for the
clock audit and failed run, and `verification/paired_rejection.json` for
the corrected evaluation.
