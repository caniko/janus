# 09 — Running the implementation in T3 Code

## Prepare one project

Extract `generative-spike-sorter` to a persistent working directory. If this is a new project and you want branches/worktrees, initialize Git and make a starting commit locally. If you are incorporating it into an existing repository, inspect its instructions and tree first; merge files deliberately rather than overwriting them.

```bash
cd /absolute/path/to/generative-spike-sorter
git init
git add .
git commit -m "Add generative spike sorter implementation package"
t3 app .
```

Git identity/signing configuration may be needed on your host; do not change global Git settings simply to make this example work. Git is optional for running the code. T3's official documentation describes folder projects, optional worktrees and the `t3 app` desktop handoff. Use the installed app's available provider and permissions rather than assuming an undocumented import API. Sources: <https://t3.codes/docs/install> and <https://github.com/pingdotgg/t3code/blob/main/docs/user/README.md> (checked 12 December 2026).

## Start the lead thread

Paste `prompts/START_HERE.md`. It is one executable implementation instruction, not a request for another plan. The agent should read the project, run the reference checks, record its environment, and take the first unmet backlog task. It makes routine local decisions within the current stage, then pauses at the two explicit human scientific gates. Gate A reviews P1 discovery plus a real ten-second NCS clip; Gate B reviews the integrated P2 overlap/burst/cross-group results.

The package's `t3.json` defines explicit Test, Demo, Doctor and Package check actions. It uses documented `scripts` entries only. None runs automatically on worktree creation, changes permission modes or deletes data. The actions invoke `scripts/task.py`, which selects the local virtual environment if present. Its configuration format follows <https://t3.codes/docs/t3-json>. The public schema URL was not retrieved in the packaging environment, so actions were checked against the documented fields and JSON syntax, not by an actual T3 desktop session.

## Local numerical environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/task.py doctor
.venv/bin/python scripts/task.py test
.venv/bin/python scripts/task.py demo --output runs/first-demo
```

On NixOS, use your existing Python development environment or a project-specific shell that exposes Python, NumPy and SciPy. Do not change the host's NixOS configuration for this package. The P0 task can add a flake and commit its lock after testing on the target machine; this handoff intentionally does not invent an unverified Nixpkgs revision or GPU driver combination.

PyTorch is a future core dependency. The supplied reference runs without it. The selected target is `torch==2.15.0`; resolve its CPU/platform wheel and transitive lock first, then select CUDA/ROCm support according to tested hardware compatibility. SpikeInterface targets `0.106.0`; dependency groups remain separately testable. Do not request large GPUs or start training just to run the reference.

## Parallel threads

After the lead stabilizes contracts, create separate worktrees for independent tasks. Each task handoff specifies: task ID, allowed files, contracts to consume, test command, acceptance evidence and a stop condition. `prompts/DELEGATE_TASK.md` is a template. The integrator reviews and merges one branch at a time.

Use the configured models/providers. This bundle does not assume particular model names, context ceilings, subscription prices or reasoning tiers. Short, narrow implementation/review tasks are preferable to repeatedly loading the entire specification. Keep one owner for every task and shared file.

## Continuation and recovery

When a thread is interrupted, open the repository in a fresh thread and paste `prompts/CONTINUE.md`. The next agent reads `planning/state.json`, the latest evidence and Git status. It resumes the earliest ready task and avoids redoing completed research. Conflicts between state and observed code/tests are resolved in favor of evidence.

Use `prompts/REVIEW_GATE.md` for a focused scientific review. Reviewers should reproduce one or more failure-sensitive tests and identify specific defects, not merely restate the intended architecture. After two ineffective repair cycles, reduce the failure to a small case and change the hypothesis.

## When user input is genuinely needed

Request the small real acquisition clip during P1-03, before Gate A; do not wait until P4. Required metadata includes: exact acquisition format/version; channel order and tetrode/shank groups; gain/offset units; reference scheme; sample-clock discontinuities; known bad channels; and geometry calibration if physical motion is to be interpreted. These facts change correctness and should not be guessed.

Paid compute, public publication and external data sharing are separate decisions. The default development and sorting workflow is local. Dataset access limitations should block only the relevant experiment, with the rest of the implementation continuing.

## What the lead should return

A concise release note with implemented capabilities, tests actually run, benchmark conditions, independent-data evidence, open limitations, exact run/export commands and the next unresolved task. Include the scientific array hashes and deterministic environment; distinguish measured runtime from estimated memory. Do not call the project complete merely because the package's original reference tests remain green.

## Human review packet, not automatic phase completion

Read `planning/review_gates.json` before selecting work. Gate decisions bind to the actual report and source/configuration hashes. After completing the packet, the lead must stop and ask the user to review it; another coding agent is not the required human reviewer. Record the decision's scope and invalidate it when the reviewed behavior materially changes. An unavailable real clip is a specific Gate A blocker, not permission to label synthetic inspection as real data.

No P2 task starts before Gate A approval. No P3/P4 or later task starts before Gate B approval. P1-03 deliberately brings NCS/NWB input and optional DANDI access into the pre-gate work. Read-only diagnostics needed to prepare the current packet may continue within that stage. These stops implement the user's explicit review requirements; ordinary local edits and tests do not acquire a new approval requirement.


## v1.2 launch controls

T3 exposes five actions: reference tests, synthetic demo, environment inspection, handoff check and **Check readiness**. The demo launcher already assigns a timestamped output folder when no path is provided, so repeated clicks retain earlier results. An explicitly reused output path fails.

The default package check validates maintained root/docs/config/planning/schema/verification metadata and numerical import/review contracts. It excludes private data and deliberately malformed reader fixtures. `python scripts/task.py check --verify-delivery-manifest` additionally verifies the listed release payload against the delivery snapshot. Use that explicit check on a fresh extracted archive; ordinary intentional edits are compatible with the default development check.

Before launch, provide the real NCS source described by Gate A or expect P0-01 to record the missing-data blocker. An NWB/DANDI implementation task does not itself authorize replacing the NCS scientific review.
