# 12 — Architecture decisions and research risks

## Decision record

| ID | Decision | Rationale and reversal condition |
|---|---|---|
| ADR-01 | Explicit zero-offline-training model first | Makes failures visible; add an encoder only after useful accuracy and a measured bottleneck |
| ADR-02 | NumPy/SciPy reference, PyTorch scientific backend | Small independent oracle plus automatic differentiation; a second autodiff framework adds cost without resolving a current need |
| ADR-03 | Fixed tetrode geometry by default | Four channels constrain only limited effective structure; enable restricted motion only with demonstrated identifiability |
| ADR-04 | Rigid pose separate from flexible deformation | Stiffness acts on meaningful deformation modes; global pose should not be accidentally penalized as wire strain |
| ADR-05 | Mechanics separate from temporal smoothness | Contact coupling and time evolution are different assumptions with different units and diagnostics |
| ADR-06 | Preserve raw acquisition path | Sorting projections/residuals may alter physiological signals; SWR/LFP workflows need their own validated path |
| ADR-07 | Confidence type is a schema field | Prevents conditional fit scores being interpreted as calibrated probability |
| ADR-08 | Existing curation/export interfaces first | Research value lies in inference and evidence, not rebuilding a waveform editor |
| ADR-09 | Offline CPU release precedes high-density/streaming | Bounded, testable implementation scope; revisit after profiling and scientific gates |
| ADR-10 | Learned forward model is a separate experiment | It changes the statistical model and cannot be credited merely as solver acceleration |
| ADR-11 | V2 segment-local indices from P0-02 | Removes storage-origin arithmetic from numerical code; explicit legacy ingress preserves old fixtures |
| ADR-12 | C2 compact cubic B-spline renderer from P0-03 | Gives well-defined timing curvature at integer centers; frozen linear reference remains a compatibility test only |
| ADR-13 | Temporal AR before spatial innovation whitening | Accounts for filtered-trace dependence; reject this restricted family when residual temporal/cross-lag checks fail |
| ADR-14 | Separate acquisition groups, mechanical graph, noise domains and inference neighborhoods | Full-ring noise information is useful without automatic unit identity sharing or fabricated wire distances |
| ADR-15 | Pinned PCA/ISO-SPLIT initialization plus early burst-merge proposals | Makes initialization concrete and exposes split-burst hypotheses before fitting unit-local history |
| ADR-16 | Real NCS ingestion during P1 and two human scientific reviews | Test core fits before investing in motion and export plumbing; automation proceeds only within the approved stage |
| ADR-17 | Anchor proposals at the local voltage extremum on their own contact | On collision seed 79631 a rebound template won 109 assignments five samples late. P2 moved no event more than 0.69 samples. Align before PCA, keep trigger provenance and use the pointwise median against sparse collisions. Do not widen the four-sample matching tolerance or force a merge. F1 rose from 0.503 to 1.000 and five new collision seeds scored 1.000. Revisit for amplitude splits and same-contact collisions. See `verification/collision_hardening.json`. |
| ADR-18 | Screen proposal atoms without rewriting discovery identities | Two templates repeated the same GIN collisions from different origins. Compare a bounded sum of independently supported atoms against the free templates. For a directed CCG pair require better late-window prediction from a shared, history-scaled footprint. Keep the P1 record and joint null alternatives. Original collision recovery rose from 2/78 to 78/78, but m57 failed. Revisit for coupled cells, weak constituents and new collision geometries. See `verification/identity_followup.json`. |
| ADR-19 | Compile the small complete-support cubic objective, not a learned initializer | Seven integer shifts per event span the allowed search. Reuse their whitened Gram matrix across hypotheses. In 64 sampled components the optimizer retained identical IDs and times. Use autograd for larger neighborhoods. Recheck parity before changing masks, the search radius or the noise operator. See `verification/refinement_followup.json`. |
| ADR-20 | Compare event proposals in the same innovation metric as refinement | On m57, 96 of 104 reference times had a nearby P1 event, but only eight had a matched proposal. Filter both data and templates, including the causal tail. Let a singleton and one sparse subset compete alongside the existing hypotheses. Keep the classic default: matched innovations helped injections but missed the common-mode boundary case. See `verification/m57_cascade.json` and `verification/neighborhood_development.json`. |
| ADR-21 | Keep overlapping support experimental | A common-median discovery view and off-group medians can recover a boundary footprint. Two windows can then alternate wins for one train. Require predictive gain across both halves for extra contacts. Use one proposal origin only for near-identical footprints with repeated shared centers. Preserve both parent records and leave identity unresolved. Revisit for synchronous cells and unstable Montague recovery. Never apply the reference transform to the final likelihood. |

## Risk register and discriminating tests

| Risk | Observable symptom | Required response/test |
|---|---|---|
| Electrode/source/template confounding | Many different trajectories fit similarly | Gauge fixes, profile likelihood/sensitivity, external calibration; freeze unsupported modes |
| Overfitting unit count | Residual falls while false positives/oversplits rise | Complexity regularization, noise-only controls, independent truth and held-out selection |
| Background absorbs spikes | Low residual but loss of synchronous/burst events | Restrict background support/rank; injection-recovery and spectral diagnostics |
| Reference transform mismatch | Good filtered fit but structured raw residual | Apply the same observation operator and audit raw-domain residual separately |
| Artificial certainty | High confidence for indistinguishable units | Explicit null/other hypotheses, calibration data and abstention |
| Inverse crime | Excellent synthetic recovery that fails under a new simulator | Independent waveform/noise generation, held-out morphology/hardware, paired recordings |
| Simulation-to-tissue mismatch | Failures on novel waveforms/artifacts | Maintain explicit fallback and model-mismatch flags; avoid claims of zero domain shift |
| Greedy overlap errors | One unit's large event hides another | Joint local fits, alternative hypotheses, compare sequential subtraction ablation |
| Burst-dependent distortion | Systematic missed/reassigned short-ISI spikes | Bounded physiological variation and separate burst/collision evaluation |
| Boundary and gap corruption | Duplicate events or false refractory suppression | Physical-clock tests, half-open ownership, halo/gap regressions |
| Unit identity switching | Same neuron acquires a new ID at chunk/motion boundaries | Session registry, lineage hypotheses and boundary identity metrics |
| Candidate-selection bias | Reported confidence ignores events never proposed | Detection coverage tests and explicit conditioning/coverage limits |
| GPU nondeterminism | Same configuration changes event topology | Deterministic kernels or explicit CPU fallback; record runtime envelope |
| Curation losses | Integer times overwrite fractional timing/alternatives | Lossless canonical sidecars and stable event-ID round trips |
| Pseudo-label confirmation | Encoder repeats the teacher's errors | Independent truth, holdout separation and disagreement audits |
| Resource overrun | Full dense design tensor or endless fitting loop | Chunk/local sparse rendering, finite budgets, checkpoint and incomplete status |
| Temporal pseudoreplication | Residual autocorrelation and artificially narrow intervals | Stable AR/innovation covariance, matched conditional support, residual diagnostics and independent coverage tests; no generic scalar-ESS posterior fix |
| False cross-tetrode identity | Shared reference or synchronous cells appear to be one neuron | Distinct-noise-domain bookkeeping, held-out joint fits and shared-artifact/synchronous-distinct-neuron negative controls |
| Burst split becomes self-reinforcing | Attenuated events cannot enter the first unit's ISI history | P2-07 cross-unit proposals before P2-02 finalization; recompute merged histories and retain two-cell hypotheses |
| Interpolation curvature discontinuity | Timing optimizer or Hessian changes at integer phase | C2 basis with independent value/first-/second-derivative checks at knots and support boundaries |
| Ungrounded stage completion | Pipeline grows while real-unit fit quality remains unknown | Gate A and Gate B require concrete evidence plus actual human review; no test/agent self-approval |

## Preregistered falsification experiments

**Geometry ambiguity.** Generate two physical parameterizations with indistinguishable observed voltages under the sparse contact layout. The estimator should preserve uncertainty or recover only the identifiable relative projection. A precise but wrong wire trajectory fails, even if its residual is excellent.

**Template/motion competition.** Simulate waveform change without motion, motion without waveform change, both, and neither. Compare fixed, motion-only, physiology-only and combined models on held-out data. Check whether each model attributes changes correctly and how its confidence behaves when it cannot.

**Collision and burst interaction.** Hold SNR/rate distributions comparable while varying temporal overlap and burst attenuation independently. Evaluate the interaction rather than inferring it from a global F1. Include simultaneous events from distinct units and short-ISI events from one unit.

**False-positive pressure.** Present noise-only, artifact-only and out-of-family waveforms. The algorithm must sometimes return no confident unit or unresolved residual. Forcing a latent neuron to explain every excursion is not success.

**Prior sensitivity.** Vary stiffness and temporal weights across a preregistered range. If a physical estimate moves substantially while the likelihood barely changes, report prior dominance. Do not choose the weight that happens to match hidden truth on the final test set.

**Acceleration benefit.** Compare deterministic initialization and learned initialization with the same forward family, refinement budget, acceptance criteria and final evaluation. Include end-to-end inference time and fallback incidence. If the gain depends on degraded accuracy, hidden preprocessing or unrealistically easy recordings, the hybrid claim fails.

## Open decisions that should be resolved with data

The best spatial basis, useful motion degrees of freedom per probe, background/noise family, spike-history model, drift knot resolution, unit-count penalty and uncertainty approximation all need experiments. The specification provides safe initial choices and tests; it does not pretend the user’s conceptual proposal uniquely determines them.

Use a short ADR update for every resolved choice: question, alternatives, experiment/measurement, decision, evidence, limitations and trigger for reconsideration. Preserve failed hypotheses. An honest negative result is part of the implementation package's scientific objective.

The initial interpolation and clustering choices are now fixed engineering baselines; an agent should implement and qualify them before opening a broad algorithm search. Temporal AR plus spatial innovation covariance is similarly a deliberately limited first likelihood. Improving it requires a failed diagnostic or a measured scientific benefit, with development/test separation preserved.

## ADR-22 — Shared transients, abstention and the training gate

Equal-loading competition rejected 1,080 false calls on matched controls
(`verification/shared_transient.json`). Unknown pickup can reproduce synchronous
spikes exactly. The explicit solver offers `shared_transient` and retains joint
spike and nuisance alternatives under `ambiguous_shared_transient`. Do not
force a point assignment or treat a shared reference as proof of pickup.

On synthetic pairs constructed with identical observations, withholding the
disputed calls **and** reporting both explanations is a pass, not a miss.
Silence, guessing or flagging without alternatives fails. Determine equivalence
from the control construction, never the prediction. Report coverage separately.
Keep miss penalties for identifiable events, including abstentions. There is
no exemption for biological recordings.

P6 training remains **NO-GO**. Reconsider only when the explicit production
solver achieves strong precision and recall on independent paired recordings
and a post-speedup profile shows that initialization limits end-to-end
performance. Neither injection recovery nor faster refinement alone qualifies
a teacher. Retain the grouped-data and calibration gates.

## ADR-23 — Test a delayed pair without deleting the extended template

A cross-tetrode average can absorb two spikes with a repeatable lag. Dropping
its distant contacts would also discard evidence for a single shared source.
Keep the extended template. If two local waveforms explain it together and
each occurs independently in both halves, let their existing candidates
compete against it. Score both on the same recorded channels with the same
noise model and per-event cost. Never infer a pair from similarity alone.

The bounded search can still miss a pair when either candidate is absent
or the first pursuit misses the compound. The Montague gain is a development
result, not proof of biological identity. See `verification/collision_refinement.json`.

## ADR-24 — Reserve a local partner for a delayed pair

On the Montague hybrid, full-ring peak suppression sometimes removed
one member of a pair before joint scoring. Keeping all suppressed peaks
would also reintroduce duplicate calls. Instead, require the delayed
source to survive and each group to show a separate peak at the expected
lag. Do not treat coincident peaks as evidence of delay.

Only a winning compound can trigger the extra trial. Keep its time window,
the original alternatives, the full-channel noise model and the event
penalty. Reject the reserved partner if the pair loses or support is
incomplete. Both jitter runs improved without losing mapped precision or
burst recall, but most remaining misses had a scored pair that lost.
The same background underlies both runs. See `verification/local_partners.json`.

## ADR-25 — Keep the current refinement budget and event cost

On two jitters of the same Montague hybrid, longer fits and extra starting
phases improved many individual scores. They also improved the alternatives
to a collision. Across 457 contests, one switched to the clean pair and
five switched away. Keep the 16-iteration production fit.

Lowering the cost of every event also favors explanations with extra spikes.
For 387 of 507 previously outscored events, no lower nonnegative cost could
make a clean pair win against all the refitted alternatives. The other
cost-sensitive cases need not share a winning cost. Keep the cost at 12.

Next, test whether isolated spikes predict changes in the waveform on the
other tetrode. Hold out the collisions and keep candidates and cost fixed.
The replay measures score changes, not recall or biological identity. See
`verification/collision_starts.json`.

## ADR-26 — Estimate remote contact gain from isolated spikes

`production(block, varying_cross=True)` lets a delayed pair compete with
time-varying waveforms. For each supported source, fit a bounded gain on
its strongest remote contact. Keep its local voltage, polarity and timing
reference fixed. Reject the curve unless it predicts isolated spikes better
than both the original template and a constant gain in both validation folds.

Do not fit a gain to a collision. Exclude calibration components from the
replay, keep the original candidate subsets and charge 12 per event.
Record each applied waveform as a version of the same unit, including after
a spatial split. This option requires measured voltages and cannot be
combined with shared-transient contrasts.

Keep the option off by default. The short calibration produced no supported
curves. The longer transfer improved collision recovery on new voltage, but
the injected trajectory repeated and the three opened paired recordings
kept their previous predictions. This is not evidence of physical motion
or better biological precision. See `verification/cross_time.json`.

## ADR-27 — Biological precision gates the CPU release

The Montague hybrid tests recovery of injected spikes. It cannot establish
cell identity in tissue. On m108, Production and Lupin each matched 13 of
18 reference spikes, but called 206 and 16 events respectively. See
`verification/sealed_paired_v2.json`.

Keep `varying_cross=False`. The option remains experimental. Freeze remote
gain, synthetic collision recovery, optimizer starts and pickup-sensor work
until the explicit CPU solver passes the paired biological gates. Ring runs
are regression checks only.

Open m108 and m139 for development alongside m14, m113 and m57. Future seals
require previously unopened recordings. Exclude all six sessions (these five
and m26), including sibling cells and other windows. Commit replay hashes
before reading any new reference timestamps. Never reuse a scored session
as an independent test.

Require mapped precision and recall of at least 0.80 and F1 no worse than
either CPU comparator on each sealed cell. P6 training remains **NO-GO**.
Passing these gates is necessary, not sufficient: ADR-22 still requires an
initialization bottleneck, grouped splits and calibration.

## ADR-28 — Judge explicit CPU recovery on all cells and identifiable cells

Supersede ADR-27's per-cell 80/80 rule. The m52 triggered peak was only
1.30 noise SD. Neither comparator recovered more than 2 of 170 spikes.
Keep such cells in the pooled result. Report both gates, including failures.

Close the m15 history-follower branch. Leave it off. Keep ADR-27's freeze
on remote gain, collisions and pickup. Test general recall changes on m108,
m57, m14, m113, m15 and Boyden 419, with m139 and m52 as weak-signal checks.
Exclude all eight, m26 and voltage-exposed Kampff 2014-11-25 Pair 3-0,
including every sibling and window of those sessions, from future seals.

Freeze voltage-only predictions twice and commit matching hashes before
opening references. Map trains one-to-one by maximum hit count at 0.2 ms.
An unmapped nonempty cell has zero F1. Report empty references without
replacement. Neither timing shifts nor unions of trains earn gate credit.

1. **All sealed cells.** Sum hits, mapped calls and reference counts before
   computing F1. Production must match or beat both MountainSort5 and seeded
   Lupin. A comparator-solvable cell has best comparator F1 >= 0.50. A loss
   of 0.20 F1 or more to that best score on any such cell is catastrophic
   and fails the release. Require zero events on every all-noise control,
   Montague ring F1 >= 0.89 and burst recall >= 0.97 on both jitters, and
   independent review PASS on the full production diff since `570a730`.
2. **Identifiable cells.** Include every comparator-solvable cell and every
   cell with reference-triggered peak >= 8 noise SD. As in paired v3, take
   the maximum absolute mean spike-band waveform over contacts and lags
   -8 through +8 ticks at 15 kHz, interpolating fractional reference times
   and dividing each contact by median absolute voltage / 0.67448975.
   Require a nonempty tier, unweighted mean production F1 >= 0.70 and
   production F1 >= best comparator F1 minus 0.03 on at least two thirds
   of this tier. Apply all thresholds before rounding.

P6 remains **NO-GO** until explicit CPU v1.0 passes or profiling shows
initialization consumes more than half of total solver time. Neither route
waives grouped splits or calibration.

## ADR-29 — Freeze v5 until the opened recordings pass

V4 failed both ADR-28 tiers. On Boyden 509 only 1 of 18 spikes reached any
train. On Kampff c14, 99 of 102 did, but only 49 mapped. More sealed data
cannot distinguish these failure modes. Treat all four sessions in
`verification/sealed_paired_v4.json` as development data from now on.

The fixed panel is m108, m57, m14, m113, m139, m15, m52, Boyden 419,
Kampff 2015-09-03 Pair 9 0A, Kampff c14, Boyden 509 and Boyden 513.
Exclude these, m26 and Kampff 2014-11-25 Pair 3-0 from every future seal,
including all windows, sibling cells, Pair 9 0B and entire animal/series
families. Session names alone cannot prove animal independence. Inventory
only by metadata and headers (`verification/unopened_pool_audit_v5.json`).

**Pre-Seal Exit Bar.** No staging, prediction or reference access for v5
until one frozen candidate passes all of the following on the full panel.
Use ADR-28's 30 s recordings, [150, 449850) at 15 kHz, one-to-one
maximum hits at 0.2 ms, STA definition and unrounded count ratios. No
credit for shifts, unions or 0.5 ms diagnostics. No replacements.

1. Identifiable means peak >= 8 SD or either comparator F1 >= 1/2.
   Require a nonempty tier and unweighted mean F1 >= 3/4.
2. Sum hits, mapped calls and references before computing pooled F1.
   Match or beat **both** MountainSort5 and seeded Lupin on **each** of
   the full 12 and the identifiable tier. Report both tables.
3. Zero catastrophes, including Boyden 509. Where best comparator F1 is
   at least 1/2, a deficit of 1/5 **or more** fails (ADR-28 boundary).
4. Zero calls on every noise control. Montague 730217 and 730219 must
   each reach F1 >= 0.89 and burst recall >= 0.97. Require parity on
   34/34 identity cases, 8/8 hybrids and shared transients, and passing
   tests with zero skips. See `verification/production_precision_v4.json`.

Passing permits a new preregistration, not release. Retain ADR-28's
independent production review, replay barrier and release criteria.
Keep followers, follower landmarks, varying cross-time support, Montague
collision tuning and naive unwhitened 5 SD residual searches closed.
P6 remains **NO-GO**.

**Pre-seal decision: frozen.** The opened panel and controls passed.
Neon-4 High approved `40c915f..aa32ad1` (see `planning/state.json`).
The audit separates 11 Boyden recordings from the excluded animals.
The [eight-month age limit in the spe-1 methods](https://www.biorxiv.org/content/10.1101/370080v2.full#sec-12)
rules out both older Kampff rats: even the latest excluded pair (Pair 9)
predates the first candidate by 824 days.

[Fiáth et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7819990/#Tab1)
reports six rats for seven penetrations with the 50 µm probe. The
[lab workbook](https://github.com/kampff-lab/sc.io/blob/0d110856ebbb2d20bf13c49c3b5d77bf622c9df4/Paired%20Recordings/Preprint%20Code/Data%20Summary.xlsx)
places c12 in c14's session and c24, c26 and c45 in three other sessions.
Those three recordings cover at least two rats other than c14's, but
the paper does not say which penetrations shared a rat. Before choosing
a pair, verify that the two recordings come from different rats and
neither comes from c14's rat. Require user approval before preregistration.

## ADR-30 — Separate proposal support from spike ownership

Common-median subtraction can hide a broad spike. Reconsider a rejected
contrast cluster only when the original voltage predicts both a shared
pulse and a second spatial component on the opposite time half. Require
both views to support each match. Keep the ordinary stability cutoff and
the transient vetoes.

An acquisition group proposes events; it does not own them. Compare
aligned full-probe shapes on held-out spikes, allowing bounded changes in
amplitude. Choose refractory-compatible events together. A winner already
reassigned across groups cannot vote for either group. Relabeling preserves
the fitted time and voltage. Reject a duplicate only if one source explains
the observation and a second source cannot justify its cost. Keep ambiguous
pairs. These decisions do not certify biological identity.

## ADR-31 — Separate published comparisons from blind biological validation

**Track A.** Require byte-identical Production replays and a win over
published KIASORT and live seeded Lupin under the published scoring rule
and at 0.2 ms. A comparison needs the same recording and window, an exact
metric and enough archived results to rescore. The [paper, Fig. 4G](https://pmc.ncbi.nlm.nih.gov/articles/PMC13322612/)
labels 514 and 551 for a different threshold, not per-file F1. No matching
outputs were verified. A full [Figshare](https://doi.org/10.25378/janelia.25298815)
session exceeds host RAM. Stop without a score (`verification/kiasort_public_audit.json`).
The user's exception permits Track B, not a claim of superiority or a
two-track pass.

**Track B.** Keep ADR-29's opened gates and ADR-28's sealed gates. Include
live CPU Kilosort4 alongside seeded Lupin and MountainSort5 in every
sealed best-comparator decision. Kilosort4 is not a proxy for KIASORT.
Compare unrounded ratios and commit the complete replay matrix before
opening references.

The public Kampff records cannot rule out c14's rat for a named pair.
Use the approved Boyden-only alternative. In [Allen et al., Methods and
Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6295521/), neurons 7 and
11 share a fixed array in one session. Only the two June 24 recordings
can form that pair, leaving May 31 for neuron 3. This separates F from C
without treating dates as animal IDs. Lock one session each from B, E,
C and F in `verification/unopened_pool_audit_v5.json`, with no replacements.
The seal cannot establish performance in rats or across collections.

## ADR-32 — Require one biological comparison and a margin before v6

**Do not ship. Sealed v6 stays frozen.** V5 failed both tiers. Add Boyden
915_8_1, 1103_1_1, 531_2_1 and 624_2_1 to ADR-29's 12 opened recordings.
All 16 are development evidence, never another blind test. Permanently
exclude the four families, including all windows and the unscored siblings
915_10_1, 915_17_1, 915_18_1, 531_2_2, 624_2_2, 624_5_1 and 624_5_2.
Keep every earlier exclusion. No sibling is opened by this decision.

**One benchmark replaces both ADR-31 tracks.** Compare Production to
official [KIASORT](https://github.com/banaiek/KIASORT), live seeded Lupin,
MountainSort5 and Kilosort4 on the same 30 s recordings. Keep
`verification/kiasort_public_audit.json` permanently: the 385-channel
simulations exceed host RAM and lack a verified recording-to-score join,
matching rule and exported trains. Neither a plot nor Kilosort4 substitutes
for KIASORT.

Run `scripts/kiasort_handoff` on a separate MATLAB PC or with a contributor
through [benchmark request #1](https://github.com/caniko/janus/issues/1).
Require a clean pinned official revision, default algorithm parameters,
fixed seed, source and electrode SHA-256 checks, environment receipts and
zero reference access. Pin `5df7aa089a72d5d83049d316ee6ddaca516893e9`
requests 300 one-second chunks. On 30 s its sample extractor calls
`randi(-26999)`. The 30-chunk diagnostic **cannot qualify**. Register an
official short-input resolution before accepting scores. Ingest the 16
opened recordings here first. Later stage only anonymous voltage and
geometry for v6. Verify and commit every arm's matching prediction pair
before opening any v6 reference. No v1.0 until the issue is resolved,
both panels have verified official outputs and Production beats all four
comparators on both panels.

**Opened exit bar.** Use one deterministic CPU thread per run, two
byte-identical prediction replays and exact `Fraction` comparisons. On
the 15 kHz [150, 449850) clock maximize one-to-one hits within 3 ticks
(0.2 ms). Report 7.5 ticks (0.5 ms) on the same mapping for diagnosis
only. No shifts, unions or replacements. Keep the 11 identifiable cells
(ADR-28 peak >= 8 SD or best comparator F1 >= 1/2) and the other five
(m14, m139, m52, Boyden 513 and 624) in the full pool. Include KIASORT
in every comparator maximum once verified. Never drop an opened cell.

1. Pool counts before computing F1. Strictly beat each comparator on
   all 16 and independently on the identifiable 11. The current maxima
   are Lupin's 592/1489 and 119/178 respectively.
2. Require identifiable unweighted mean F1 >= 3/4 **and** >= the highest
   comparator mean + 1/20. Lupin's exact 11-cell mean is
   1148499295896347/1655438862300300. Adding 1/20 gives
   615635619505681/827719431150150, below 3/4. The current floor is 3/4,
   not the rounded Lupin mean plus five points.
3. On at least 2/3 (8 of 11), reach best per-cell F1 minus 3/100.
   Across all 16 permit zero catastrophes: best >= 1/2 and deficit
   >= 1/5, including equality.
4. Require >= 162 passing tests with zero skips, no calls on 11/11 noise
   controls, Montague 730217 and 730219 each F1 >= 89/100 and burst
   recall >= 97/100, 34/34 identity, 8/8 hybrid, 14/14 neighborhood and
   300/300 shared transient parity. Require Gemini 4 Neon (high) on the
   literal candidate diff with `VERDICT: APPROVE`.

Passing allows a new preregistration, not release. Require approval and
at least four verified independent sessions. Keep ADR-28's blind protocol
and apply the stricter pooled, mean, win-rate and catastrophe rules above
to the new panel with its own denominators. No staging until then.
`verification/unopened_pool_audit_v6.json` records no stageable panel (`0`
drop-in 32-ch 30 kHz animal-disjoint sessions and `0` voltage-only anonymous
stageable sessions; `5` provenance-verified 12-ch 20 kHz CRCNS `hc-1` rats
remain frozen pending blind extraction, author confirmations, approved ADR-34,
and distinct sealed KIASORT authorization).
Keep ADR-29's closed experiments off, including standalone spatial whitening
thresholds, blind whole-train cosine merges and size-based duplicate deletion.
No local MATLAB installation or unofficial KIASORT. P6 remains NO-GO
unless initialization exceeds half the measured wall time.

## ADR-33 — One short-input KIASORT profile for the opened 16

**Approved: Path B for the opened 16 only. Sealed v6 stays FROZEN. Do not ship.**
This replaces only ADR-32's default-parameter requirement for the opened
KIASORT arm. It is a Janus protocol, not an upstream fix or endorsement.
[KIASORT #3](https://github.com/banaiek/KIASORT/issues/3) remains open.
The [old diagnostic](https://github.com/caniko/janus/issues/1#issuecomment-7803524350)
cannot qualify, even in part. Do not reuse its output or infer a score for
Boyden 509. `short_input_resolution.status` in `planning/state.json` is
`approved`. Two fresh matching runs are still required for [Janus #1](https://github.com/caniko/janus/issues/1).

**Why not longer inputs?** At `5df7aa089a72d5d83049d316ee6ddaca516893e9`
the root `run_kiasort_nogui.m` applies `cfg_overrides` after all defaults.
For N frames at F Hz, the
[sampler](https://github.com/banaiek/KIASORT/blob/5df7aa089a72d5d83049d316ee6ddaca516893e9/kiaSort_main_extract_sample_data.m#L79-L86)
sets `S = min(60 * maxSampleSpan, N/F)` seconds. Line 149 needs
`floor((S / numSampleChunks) * F) - sampleChunkDuration * F + 1 >= 1`.
Defaults are `Inf`, 300 and 1 s respectively. At 30 kHz the inclusive
minimum is 9,000,000 frames (300 s): the bound is 1 there, 0 one frame
earlier. Line 108's `round(S * F / 2)` is positive at that floor too.
This is a sampling bound, not a guarantee of sort quality or success.

The opened manifest's ETag-checked `acquisition/ElectricalSeries/data`
headers give these frame counts (seconds = frames / 30,000, rounded here).
No signal or reference samples were needed for this audit.

| Key | Frames | Seconds | Meets floor |
|---|---:|---:|:---:|
| m108 | 30532101 | 1017.736700 | yes |
| m57 | 6057630 | 201.921000 | **no** |
| m14 | 8922830 | 297.427667 | **no** |
| m113 | 9650880 | 321.696000 | yes |
| m139 | 11668801 | 388.960033 | yes |
| m15 | 13954100 | 465.136667 | yes |
| m52 | 23850000 | 795.000000 | yes |
| boyden419 | 14833937 | 494.464567 | yes |
| kampff9 | 17797440 | 593.248000 | yes |
| kampff14 | 32401361 | 1080.045367 | yes |
| boyden509 | 14599904 | 486.663467 | yes |
| boyden513 | 14469930 | 482.331000 | yes |
| boyden915 | 11909120 | 396.970667 | yes |
| boyden1103 | 11613440 | 387.114667 | yes |
| boyden531 | 18120810 | 604.027000 | yes |
| boyden624 | 14449722 | 481.657400 | yes |

**Path B.** Use `adr33_30_chunks` on the clean pin. The sole algorithm
override is `numSampleChunks=30`, the largest count of whole default
one-second chunks that fits. Every interval gives `randi(1)`. This uses
all 30 s once for sampling, with no jitter or extra training context.
Cropping a longer sort would not undo learning from later voltage, and
two sessions cannot supply that context. Keep all five arms on the same
first 900,000 frames, the same hashes, seed 0, one CPU thread and ADR-32's
15 kHz [150, 449850) scoring window, mapping and gates. No padding, tiling,
substitutions, tuning or curation. Require MATLAB R2024b or newer for both
runs. R2022b rejected `median(...,'omitmissing')` before sampling.

**Positive evidence.** The root runner returns no counts. The sample MAT
file and post-hoc log are not final predictions. For this single sorting
chunk (120 s capacity), `kiaSort_main_sortData.m:690` gets per-field lengths
from [the writer](https://github.com/banaiek/KIASORT/blob/5df7aa089a72d5d83049d316ee6ddaca516893e9/saveh5SpikeData.m#L15-L45)
but does not return them. Empty arrays skip both creation and writing.
The [kit](issues/kiasort_benchmark_request.md) observes the writer's return
without changing upstream bytes, and attests completion only after normal
runner return. Only two observed zero lengths and an existing empty results
directory permit fileless zero. Otherwise require both valid final vectors
matching the counts. Empty or all-negative vectors keep their own hashes.
An empty prediction after scoring crop is a separate case. Compare evidence
as well as trains across fresh replay IDs. These are contributor attestations,
not signatures. Keep zero scores in both applicable pools. No sealed staging,
reference access by the contributor, or change to the release bar.

## ADR-34 — One blind holdout at its acquisition rate (proposed)

**Not approved. Sealed v6 remains FROZEN, `ship: false`, and `release_policy.status: "DO NOT SHIP"`.**
Metadata outreach and synthetic qualification only. No acquisition, staging,
blind predictions, scoring or release. `planning/state.json` preserves
`pre_seal_v6.verified_independent: 0` (0 drop-in 32-ch 30 kHz animal-disjoint
sessions; 0 voltage-only stageable sessions) while reconciling the
`verification/unopened_pool_audit_v6.json` inventory count of `5`
provenance-verified 12-ch 20 kHz CRCNS `hc-1` rats (`D157`, `D163`, `D166`,
`D170`, `D171`; `4` excluding antidromic `D166`). Inventory counts do not
unlock a panel.

**Select once, before voltage.** At a preregistered metadata cutoff take the
first eligible branch below. Require at least four verified independent
animals, one session and one paired cell per animal. Retain all ADR-28–32
animal, series, sibling and window exclusions. A date, penetration, patch
number or second retina does not establish independence. Record the provenance
replies and the exact deterministic selection before acquisition. For multiple
eligible records per animal, use the lexicographically first stable recording
ID. Never rank by signal, reference availability after opening, sorter output
or score.

1. **Email #1 → CRCNS `spe-1` / DANDI `000618`.** Prefer the 32-channel,
   30 kHz drop-in if the authors establish at least four distinct terminal rats
   disjoint from `c14` and every other excluded family. Require a rat crosswalk
   or explicit non-recovery and session/date evidence that proves the same
   separation. Keep the existing 30 kHz acquisition and 15 kHz spike-band path.
2. **Otherwise Email #2 → `PAIRED_MEA64C_YGER`.** Require recording → retina →
   mouse provenance for at least four distinct mice. Certify the exact
   64-channel, 20 kHz subset, contact order, locations, origin, conversion and
   reference alignment. The 252-contact Zenodo originals are not that subset
   and the archives contain references. Require a separate blind voltage export
   and qualify the 2-D geometry, grouping and sorter settings synthetically
   before admission. Do not copy the silicon shank map.
3. **Otherwise Email #3 → CRCNS `hc-1`.** Confirm `D157`, `D163`, `D170` and
   `D171` are distinct rats. Proposed segments: `d15711.001`, `d16311.001`,
   `d17012.001`, `d17111.001`, respectively. `D166` (`d16613.001`) has an
   antidromic-drive note: exclude by default, allow only as a separately
   justified fifth rat declared before selection, never a replacement. Require
   per-segment confirmation of channels, clock and physical wiring below.

If none qualifies, stay frozen. Never mix cohorts to reach four. Once
registered, any failed check stops the panel, not a switch to another animal,
segment, window or branch.

**Operator boundary for `hc-1`.** Only an authorized external custodian may
handle the mixed container, outside Janus, contributor and agent-visible
storage. Pin archive/member, matching XML, byte order, signedness, EC-only
channel identities (no filtered intracellular copies), calibration, start
frame, absence of gaps and paired-reference clock/delay. No inferred
alignments. Never target `.res*`, `.clu*`, `.spk*`, `.fet*` or `/units`. Keep
the mixed file and all source bindings private.

After approval only, `scripts/blind_staging/extract_hc1_voltage.py DAT XML NEW_DIRECTORY`
takes matching basenames and a fresh destination outside both input trees. The
checkout must explicitly say `UNFROZEN`; there is no CLI bypass. Test-only
state and synthetic NeuroScope pairs live in pytest `tmp_path`.

- Require 16 bits, 14 channels, 20,000 Hz, positive length divisible by 28 and
  a separate `{12,13}` group. Hash the entire interleaved file under custody.
  Only bytes `[28t,28t+24)` enter `voltage.bin`, unchanged `<i2` counts in ADC
  order. The discarded four bytes per frame contribute to the private input
  hash, never the voltage. This is projection, not zero-byte access by the
  custodian.
- Retain `staging_receipt.json` privately: frame count, input/XML/output
  SHA-256, stripped indices, group lists, rate, range, amplification, offset
  and nominal µV/count = `voltageRange × 10^6 / (65536 × amplification)` (20 V
  and 1000 → `0.30517578125`). Confirm scale and offset convention
  independently. `split_2x6` gives membership, not depth or coordinates.
  `ungrouped_12_requires_wiring_map` cannot authorize inference. Require a
  verified ADC-to-site map for both. Do not infer shanks from `skip`, parity,
  adjacency or XML list order.
- The extractor projects all complete frames. The custodian verifies the
  receipt, rejects fewer than 600,000 frames, and exports only the first
  600,000 EC frames (14,400,000 bytes), with a separate slice hash. Send an
  anonymous key, frame-major counts, ADC-ordered finite XYZ in µm (`<f8`,
  12 × 3), confirmed group IDs and a strict manifest of protocol, map,
  calibration, clock, slice and hashes. Verify both ends. No mixed hash, free
  text, identity, sidecar or reference reaches a sorter.

**Native 20 kHz adapters and synthetic evidence.** All arms get the same first
30 s, no padding, repetition, extra training context or resampling at 20 kHz.
Pin versions, hashes, seeds, one CPU thread and the failure policy before
staging. `tests/test_hc1_blind_extractor.py` verifies synthetic `<i2`
projection, freeze enforcement, sidecar rejection and a four-second (80,000-frame)
12-channel two-shank CPU smoke across Janus Production, Kilosort4 4.1.7
(`nearest_templates=100`, `nearest_chans=6` for the two-shank 12-ch geometry;
pinned `wTEMP.npz` SHA-256 `cae1c96f8f4150be0a39627515750b70c4bc3548177cf487ae3c013f1ca6abd8`),
MountainSort5 0.5.10 and seeded Lupin. This synthetic smoke does not certify a
real wiring diagram, Yger qualification, biological accuracy or a sealed replay.
Bind new loaders to the manifest; retain KS4 100/10 for 32/30k and 64/20k
unless separately preregistered.

**Scoring and admission gates.** Use segment-relative acquisition ticks,
cropping predictions and references identically and preserving fractions:

| Acquisition | First 30 s | Native half-open scoring interval | Inclusive 0.2 ms | Diagnostic 0.5 ms |
|---|---:|---|---:|---:|
| 20 kHz | 600,000 | `[200,599800)` | 4 ticks | 10 ticks |
| 30 kHz | 900,000 | `[300,899700)` | 6 ticks | 15 ticks |

On the spike-band grid use ADR-28 STA lags `k/15000 s`, `k=-8…8` (20 kHz:
`4k/3` ticks), linear interpolation and complete windows only. Pool counts
before `2 TP / (reference + mapped calls)` using exact `Fraction` ratios.

1. **Opened exit first.** Resolve [Janus #1](https://github.com/caniko/janus/issues/1)
   with official outputs and pass ADR-32 on the opened 16/11 against all four
   comparators, including Gemini 4 Neon (high) `VERDICT: APPROVE` on the
   literal candidate diff.
2. **Independent sealed authorization.** Commit explicit human approval,
   `UNFROZEN` status, panel ID, protocol/manifest SHA-256s, provenance,
   geometry/calibration/clock bindings, and a distinct approved
   `release_policy.kiasort.sealed_authorization` (ADR-33 applies only to the
   opened 16). Qualify rate-aware sealed batch, replay and ingest checks before
   acquisition.
3. **Official KIASORT only, not run here.** External clean
   `5df7aa089a72d5d83049d316ee6ddaca516893e9`, MATLAB R2024b+, CPU, no
   parallelism, seed 0, proposed `adr33_30_chunks` (`numSampleChunks=30`) under
   the new sealed approval, with normal return, integer writer counts and
   strict fileless-zero rules.
4. **Seal before reference access.** Require two fresh deterministic
   single-thread CPU runs per arm and session across all five arms, committing
   hashes and receipts before a separate authorized evaluator opens any
   reference.
5. **Apply ADR-32 margins with new denominators.** Strictly beat each
   comparator on pooled F1 overall and on the nonempty identifiable tier, meet
   the unweighted mean floor `max(3/4, best comparator mean + 1/20)` and `>= 2/3`
   win-rate within `3/100`, with zero catastrophes across all cells. No
   automatic release.
