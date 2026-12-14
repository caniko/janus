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
