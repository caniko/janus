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
