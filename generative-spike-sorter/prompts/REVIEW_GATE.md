# Review the current scientific gate

Read the current phase/task and its evidence. Inspect the implementation, not just its documentation. Review the forward/observation equation, parameter gauges, masking/time conventions, truth separation, model-selection criteria, uncertainty labels and reproducibility scope.

Reproduce the most failure-sensitive targeted tests. Try at least one independent negative/adversarial case relevant to the change: indistinguishable units, masked NaNs, a gap/boundary overlap, scale invariance, no-event control, low-information geometry or source-model mismatch. Avoid broad unrelated testing.

Report concrete blocking defects with paths, reproduction and impact. Distinguish algorithm errors, unsupported claims, missing evidence and optional improvements. A reviewer must not certify biological correctness from the supplied fixed-template fixture. State whether the technical acceptance criteria pass, fail or remain unmeasured, and cite the exact observed evidence.


This is an agent technical review, not human authorization. For Gate A or Gate B, prepare the evidence packet and recommendation, then stop for the user's actual scientific review. An agent's PASS cannot set `planning/review_gates.json` to approved. Gate A includes unknown-template fits and an actual ten-second NCS clip; Gate B includes overlap, burst-merge and cross-tetrode controls. Verify the review packet and source hashes before presenting them; retain the user decision reference only after it exists.
