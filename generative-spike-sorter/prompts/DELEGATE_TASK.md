# Scoped task handoff

Task ID: `<ID from planning/backlog.json>`

Objective: `<concrete deliverable>`

Allowed files: `<explicit paths or directory ownership>`

Read: `AGENTS.md`, `planning/review_gates.json`, the task entry, the shared contracts and `<relevant specification>`.

Acceptance evidence: `<specific test/benchmark, fixtures, expected invariants>`.

Implement and verify this task within its file ownership. Do not edit shared contracts without coordinating with the lead. Do not use truth labels in fitting or change benchmark thresholds to hide a failure. Preserve raw inputs and do not download data/model weights unless this task explicitly calls for the authorized source.

Return the changed files/commit, tests and actual results, assumptions, remaining defects and integration requirements. If blocked, provide the smallest reproduction and continue independent in-scope work. The lead will integrate; do not concurrently merge another worker's branch.


Before starting, run `python scripts/task_readiness.py --check <TASK_ID>`. Respect the task's `required_gates`; a worktree or delegated thread does not bypass Gate A/B. Do not edit approval metadata, start a later phase, or substitute synthetic evidence for the required human review.
