# Generative Spike Sorter — t3code implementation package

**CPU engineering prototype. Do not ship.** The v1.2 specification (12 December 2026) describes a broader system than the `gensort` Python package. The reference fits supplied templates. The research code also supports provisional unit discovery, overlap refinement, session readers and curation. Neither requires offline neural-network training.

**ADR-32: sealed v6 is FROZEN (0 stageable independent sessions; 5 provenance-verified 12-ch 20 kHz `hc-1` rats unstageable without blind extraction, author confirmations, approved ADR-34, and distinct sealed KIASORT authorization).** V5 failed both tiers. The 16 opened recordings are development data only. Do not stage new recordings or open references. P6 and closed experiments stay off. ADR-33 Path B (`adr33_30_chunks`) is approved for the opened 16 only; official KIASORT results on `caniko/janus#1` remain pending.

## Start here

1. Work from `generative-spike-sorter`. With T3 Code, use `t3 app /absolute/path/to/generative-spike-sorter` or select the folder in the desktop app.
2. Read [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) for the evidence and limitations, and [CPU_RUNBOOK.md](CPU_RUNBOOK.md) for the qualified environment, `gensort-bundle` and `scripts/check_adr32.py`.
3. Use `AGENTS.md`, `planning/backlog.json` and `planning/state.json` for current work. `prompts/START_HERE.md` describes the original Gate A handoff, not permission to start a new evaluation.

T3 Code is the development interface; the scientific product is a local Python application. It needs no T3 runtime or language-model service to sort recordings. T3's official project guide describes folder projects and optional Git worktrees: <https://t3.codes/docs/install> and <https://github.com/pingdotgg/t3code/blob/main/docs/user/README.md>.

## Run the included reference

On a system with Python 3.11 or newer:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-reference.txt -e .
.venv/bin/python scripts/task.py check
.venv/bin/python scripts/task.py demo --output runs/first-demo
```

If NumPy and SciPy are already available, installation is optional:

```bash
python scripts/task.py check
python scripts/task_readiness.py
python scripts/task.py demo --output runs/first-demo
```

The launcher selects the repository's `.venv` if present and sets the source path and numerical thread controls before imports. Choose a new demo output directory. `requirements-reference.txt` pins the reference dependencies, not the full research stack. For the zero-skip test gate use the CPU environment, published `sorrel-ephys==0.6.0`, isolated legacy Phy `runs/sorrel-051`, and hash-verified comparator stack in the runbook, not this minimal install.

The included kernel is intentionally small: fixed, supplied templates; deterministic event proposals and local refinement; continuous fractional offsets; additive overlaps; masks; a graph stiffness prior helper; separate synthetic truth; evaluation and provenance. The synthetic templates are privileged information for an operator test. This is **not an unknown-template spike-sorting benchmark** and is not evidence that drift or geometry can be recovered.

## Curation and receipt checks

`gensort-bundle export`, `validate` and `import` exchange `janus-bundle/v1` directories. Validation checks the immutable files. Import also checks the original native fit and replays the journal in memory. Export and import run a trusted Python factory you supply. Never run one supplied by a bundle.

`python3 scripts/check_adr32.py REPORT` diagnoses an opened score report without reading recordings. A single report cannot pass. See the [CPU runbook](CPU_RUNBOOK.md) for repeat, official comparator and evidence inputs. Even a pass cannot authorize staging or release.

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

`planning/backlog.json` is the 32-task graph. `planning/review_gates.json` records operator-authorized approvals for Gates A and B. These are engineering milestones, not biological qualification. `schemas/` contains machine-readable handoff contracts. The reference CLI uses `configs/smoke.json`, not the research examples `configs/research_tetrode.example.json` and `configs/research_dense.example.json`.

## Design commitments

- Start with four-contact tetrode groups and trusted acquisition metadata. Fit effective relative motion only where information supports it.
- Fit observed voltage with an acquisition-aware operator. Filtering, referencing, scaling and masks apply consistently to predictions and observations.
- Preserve raw voltage and timing. A sorting residual is a model diagnostic, not automatically a denoised LFP or a valid replacement for SWR analysis.
- Keep a continuous waveform basis and a small set of constrained motion parameters before considering a learned forward field.
- Preserve joint alternatives for overlapping events. An uncalibrated residual score must not be labeled a posterior probability.
- Separate same-environment determinism, cross-platform numerical agreement, scientific accuracy and statistical calibration.
- Require evidence before adding a neural initializer, arbitrary geometric degrees of freedom or real-time claims.

## Delivery boundaries

The research code includes PyTorch gradients, bounded motion experiments, Neuralynx, Open Ephys and NWB readers, and NWB/Phy export. The paired comparisons did not establish biological accuracy. Joint fitting of electrode/tissue motion, calibrated posterior probabilities and a validated unknown-unit sorter remain out of scope for the reference. `verification/REPORT.md` describes the initial delivery only.

No external dataset or third-party source code is redistributed. External datasets, code and model artifacts need their own attribution, licenses, version checks and hashes. The project owner should choose a distribution license before publishing this new repository.

## Scientific contract carried forward from v1.1

P0 now requires segment-local v2 indices and a C2 cubic B-spline renderer. P1 uses a concrete pinned PCA/ISO-SPLIT baseline and brings real NCS plus local NWB reading forward. P2 explicitly introduces temporal AR and full-array innovation covariance, cross-group joint-fit proposals, and early asymmetric-CCG burst-merge proposals. Source-verified ecosystem targets and unresolved release claims are distinguished in the specifications.

Gate A covered unknown-template discovery and a ten-second NCS inspection. Gate B covered integrated overlap, burst and cross-tetrode diagnostics. Both passed under the operator's conditional authorization without waivers. The package does not contain a real lab recording.

An AST import-boundary checker covers numerical code. A checked migration converts v1 event coordinates to segment-local v2 indices. `scripts/task_readiness.py` enforces the recorded dependency/review order. The C2/AR/unknown-template experiments are separate from the supplied-template demo.


## v1.2 operational revision

- Synthetic reader fixtures under `tests/fixtures/` are visible to Git, including nested Zarr trees. Companion lab formats remain ignored outside that exception.
- Optional `torch`, `init`, `io`, `dev` and separate fallback/remote extras preserve the small reference install. See Chapter 14 for selected pins and native-build controls. `requirements-linux-x86_64-cp312.lock` covers the tested CPU environment, not CUDA or the initializer fallback.
- The demo action already creates a fresh timestamped `runs/` directory. T3 now also exposes **Check readiness**.
- The normal package check verifies maintained metadata and architecture contracts without hashing the delivery snapshot. To check a fresh archive's listed payload, run `python scripts/task.py check --verify-delivery-manifest` before development edits. It does not authenticate the publisher or audit unlisted local data.
- Gate A required a **local real four-channel NCS source with at least ten acquired seconds** under `data/gate_a/ncs/` or at a recorded external path. GIN satisfied this requirement. A public DANDI/NWB clip is not an automatic substitute.
- P0-02 production v2 requires `amplitude_rel` plus unit-level `baseline_amplitude_uv` and a declared gauge, together with segment-local timing. The shipped coordinate-only legacy migration is explicitly incomplete for that production contract.

`configs/production_event.example.json` and `configs/production_unit.example.json` illustrate the proposed amplitude/timing contract. Their positive values are illustrative, not estimates from a biological recording. Development extras enable the complete JSON Schema tests; the minimal reference can run its numerical tests without those extras.
