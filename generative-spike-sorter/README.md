# Generative Spike Sorter — t3code implementation package

**Version 1.2 · revised 12 December 2026.** Working repository name: `generative-spike-sorter`; Python import name: `gensort`.

Build a reproducible spike sorter that explains extracellular voltage with overlapping neural events, constrained waveform variability, relative electrode/tissue motion, background components and explicit ambiguity. The first useful product requires **no offline neural-network training**. An optional encoder may later accelerate inference against the same explicit forward model.

## Start here

1. Extract this folder and open it as a project in T3 Code. Use `t3 app /absolute/path/to/generative-spike-sorter` with the desktop app running, or select the folder in the app.
2. Read `IMPLEMENTATION_STATUS.md`; it distinguishes the included reference code from the research system still to build.
3. Paste `prompts/START_HERE.md` into one lead-agent thread. The prompt tells the agent to execute, verify, and keep progress on disk through **Gate A**, then stop for your scientific review.
4. The lead agent reads `AGENTS.md`, `planning/backlog.json` and the relevant specifications, then implements the first unmet dependency. Separate worktrees are useful for independent adapters, evaluation and documentation.

T3 Code is the development interface; the scientific product is a local Python application. It needs no T3 runtime or language-model service to sort recordings. T3's official project guide describes folder projects and optional Git worktrees: <https://t3.codes/docs/install> and <https://github.com/pingdotgg/t3code/blob/main/docs/user/README.md>.

## Run the included reference

On a system with Python 3.11 or newer:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-reference.txt -e .
.venv/bin/python scripts/task.py test
.venv/bin/python scripts/task.py check
.venv/bin/python scripts/task.py demo --output runs/first-demo
```

If NumPy and SciPy are already available, installation is optional:

```bash
python scripts/task.py test
python scripts/task.py check
python scripts/task_readiness.py
python scripts/task.py demo --output runs/first-demo
```

The launcher sets the source path and reproducibility-related process variables before importing numerical libraries. It selects the repository's `.venv` if present. A demo output directory must be new. `requirements-reference.txt` records the numerical package versions actually used to verify this bundle; it is **not** a complete transitive lockfile. Resolve and commit a complete lockfile on the target machine during P0.

The included kernel is intentionally small: fixed, supplied templates; deterministic event proposals and local refinement; continuous fractional offsets; additive overlaps; masks; a graph stiffness prior helper; separate synthetic truth; evaluation and provenance. The synthetic templates are privileged information for an operator test. This is **not an unknown-template spike-sorting benchmark** and is not evidence that drift or geometry can be recovered.

## What is specified

| Document | Purpose |
|---|---|
| `docs/00_product_scope.md` | Product boundaries, decisions and definition of success |
| `docs/01_scientific_basis.md` | Evidence audit and limits of the original claims |
| `docs/02_mathematical_model.md` | Forward operator, objective, mechanics and identifiability |
| `docs/03_architecture.md` | Modules, interfaces, memory model and ownership |
| `docs/04_inference_algorithm.md` | Initialization, alternating inference and model selection |
| `docs/05_data_contracts_and_integrations.md` | Neuralynx, Open Ephys, SpikeInterface, NWB and curation |
| `docs/06_validation_and_benchmarks.md` | Ground-truth evaluation, ablations and release gates |
| `docs/07_amortization_and_training.md` | Optional encoder, training separation and fallback |
| `docs/08_implementation_roadmap.md` | Dependency-ordered implementation tasks |
| `docs/09_t3code_execution.md` | Launch, delegation, continuation and review procedure |
| `docs/10_reproducibility_and_operations.md` | Determinism envelope, provenance and recovery |
| `docs/11_configuration_and_results.md` | Planned configurations, command surface and result contract |
| `docs/12_decisions_and_risks.md` | Architecture decisions, failure modes and falsification |
| `docs/13_review_amendments.md` | Review resolution, qualifications and implementation boundaries |
| `docs/14_environment_and_launch.md` | Optional extras, native build controls, qualified clustering fallback and launch policy |

`planning/backlog.json` is the 32-task graph. `planning/state.json` is the initial progress record. `planning/review_gates.json` contains the two pending human reviews; package validation accepts this initial state but blocks progress beyond an unapproved gate. `schemas/` contains machine-readable handoff contracts. `configs/research_tetrode.example.json` and `configs/research_dense.example.json` specify the **future** system; the reference CLI does not implement those configurations. `configs/smoke.json` is the reference configuration.

## Design commitments

- Start with four-contact tetrode groups and trusted acquisition metadata. Fit effective relative motion only where information supports it.
- Fit observed voltage with an acquisition-aware operator. Filtering, referencing, scaling and masks apply consistently to predictions and observations.
- Preserve raw voltage and timing. A sorting residual is a model diagnostic, not automatically a denoised LFP or a valid replacement for SWR analysis.
- Keep a continuous waveform basis and a small set of constrained motion parameters before considering a learned forward field.
- Preserve joint alternatives for overlapping events. An uncalibrated residual score must not be labeled a posterior probability.
- Separate same-environment determinism, cross-platform numerical agreement, scientific accuracy and statistical calibration.
- Require evidence before adding a neural initializer, arbitrary geometric degrees of freedom or real-time claims.

## Delivery boundaries

The package provides a build specification and a tested starting kernel, not a validated universal sorter. No biological recording was analyzed to establish accuracy. Full unknown-unit inference, PyTorch automatic differentiation, motion estimation, probabilistic calibration, lab readers, NWB/Phy export and training remain implementation tasks. Exact initial results and limitations are in `verification/REPORT.md`.

No external dataset or third-party source code is redistributed. External datasets, code and model artifacts need their own attribution, licenses, version checks and hashes. The project owner should choose a distribution license before publishing this new repository.

## Scientific contract carried forward from v1.1

P0 now requires segment-local v2 indices and a C2 cubic B-spline renderer. P1 uses a concrete pinned PCA/ISO-SPLIT baseline and brings real NCS plus local NWB reading forward. P2 explicitly introduces temporal AR and full-array innovation covariance, cross-group joint-fit proposals, and early asymmetric-CCG burst-merge proposals. Source-verified ecosystem targets and unresolved release claims are distinguished in the specifications.

Gate A follows unknown-template discovery and an actual ten-second NCS inspection. Gate B follows integrated overlap, burst and cross-tetrode diagnostics. Human approval is required at both; missing data is reported as a blocker rather than replaced by the toy demo. The package does not contain a real lab recording, so the first implementation stage must obtain an authorized clip.

Two small safeguards are executable now: an AST import-boundary checker for numerical code, and a checked v1-to-segment-local-v2 reference event migration. `scripts/task_readiness.py` enforces the recorded dependency/review order. These additions do not implement the planned C2/AR/unknown-template solver.


## v1.2 operational revision

- Synthetic reader fixtures under `tests/fixtures/` are visible to Git, including nested Zarr trees. Companion lab formats remain ignored outside that exception.
- Optional `torch`, `init`, `io`, `dev` and explicitly separate fallback/remote extras preserve the small reference install. See Chapter 14 for selected pins and native-build controls; the entire research stack is not claimed resolved or tested here.
- The demo action already creates a fresh timestamped `runs/` directory. T3 now also exposes **Check readiness**.
- The normal package check verifies maintained metadata and architecture contracts without hashing the delivery snapshot. To check a fresh archive's listed payload, run `python scripts/task.py check --verify-delivery-manifest` before development edits. It does not authenticate the publisher or audit unlisted local data.
- Gate A's default is a **local real four-channel NCS source with at least ten acquired seconds**. Put it and acquisition metadata under `data/gate_a/ncs/`, or record an external source path before launch. The package ships none. A public DANDI/NWB clip does not automatically substitute; missing input is recorded in P0-01 while independent work continues.
- P0-02 production v2 requires `amplitude_rel` plus unit-level `baseline_amplitude_uv` and a declared gauge, together with segment-local timing. The shipped coordinate-only legacy migration is explicitly incomplete for that production contract.

`configs/production_event.example.json` and `configs/production_unit.example.json` illustrate the proposed amplitude/timing contract. Their positive values are illustrative, not estimates from a biological recording. Development extras enable the complete JSON Schema tests; the minimal reference can run its numerical tests without those extras.
