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
