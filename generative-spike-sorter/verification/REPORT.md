# Verification report — handoff version 1.2

Verified on 12 December 2026 in Linux x86_64 with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Package code is 0.1.2. Numerical child processes used one OMP/OpenBLAS/MKL thread and `PYTHONHASHSEED=0`.

## Observed results

| Check | Result |
|---|---|
| Complete unittest suite | **61 passed**, final evidence run 5.068 s; no skips |
| Test composition | 18 original reference + 17 import/migration + 14 review-gate + 5 launch/delivery + 3 Git-ignore + 4 proposed-schema tests |
| Development package check | Pass: maintained metadata/Python syntax, required artifacts, 32-task acyclic graph, state agreement, import boundaries and review-gate contract |
| Actual gate state | A and B `not_ready`; Gate A data `not_provided`; only P0-01 ready; no human approval recorded |
| Default demo launches | Two invocations create separate folders and identical event output; explicit output reuse fails without modifying prior files |
| Mutable source/state and delivery hashes | Legitimate edits pass normal checks; opt-in delivery verification rejects their stale hashes |
| Fixture visibility | Synthetic NCS/dat/NWB/HDF5/Zarr paths visible; real-format paths outside exception and private data/cache paths ignored |
| Demo truth events / predictions | 12 / 12 |
| Correct matches / false positives / false negatives | 12 / 0 / 0 |
| Toy precision, recall and F1 | 1.0 each |
| Matching tolerance | 0.75 samples, equivalent to 25 microseconds at 30 kHz |
| Maximum absolute matched timing error | 0.04155782 samples |
| Median absolute matched timing error | 0.45658893 microseconds |
| Separate-process fit after temporary truth file removal | Passed |
| Scientific arrays and events NPZ bytes in replay | Exactly equal in this environment |
| Local JSON schemas | All five structurally valid; research/production examples and backlog conform |
| Python wheel build | Successful, 0.1.2, with no dependency downloads/build isolation |
| Isolated native ISO-SPLIT build | Passed on Python 3.12.16/NumPy 2.3.5 with explicit GCC/G++14.2.0 and pybind11 2.13.6 |
| Native initializer smoke | Ten fresh-process outputs identical on one fixed, well-conditioned feature fixture; two clusters |
| Optional local I/O/fallback/dev profile | Metadata-only resolver success for 46 distributions on current CPython3.12/Linux; no installation/runtime validation |

The numerical fit results are **known-template operator-fixture results**, not estimates of accuracy on brain recordings. Synthetic generation and fit share a renderer; the dictionary and noise scales are supplied. The fixture has 12,000 acquired samples (0.4 s), four channels, two templates and a 50 ms gap.

## Reproduce the reference and development checks

From the repository root with its reference dependencies and `dev` extra installed:

```bash
python scripts/task.py doctor
python scripts/task.py check
python scripts/task_readiness.py
python scripts/task.py test
python scripts/task.py demo --output runs/verification-demo
python scripts/verify_reference.py --output runs/verification-evidence
```

Each named output path must be new. `verify_reference.py` runs the tests, generates a temporary fixture, removes its generated truth file, and runs an independent `fit` process using only the recording/templates/config. It compares all event arrays and stores compact evidence; temporary voltage is discarded when the check completes. The minimal reference does not require the schema-validation dependency; without the `dev` extra the proposed-contract class reports a skip rather than pretending those schema tests ran.

For an untouched delivery snapshot, explicitly request:

```bash
python scripts/task.py check --verify-delivery-manifest
```

This verifies the files listed by the manifest, not authenticity or unlisted user data. The ordinary development check intentionally does not enforce old payload hashes after legitimate edits. Root/docs/config/planning/schema/verification metadata is validated; private data and deliberately malformed reader fixtures are excluded and must be tested by their dedicated adapters. Final archive construction regenerates the delivery manifest and verifies CRC, listed byte/hash equality, and both default and opt-in checks on a freshly extracted copy.

The offline packaging command that succeeded was:

```bash
python -m pip wheel --no-deps --no-build-isolation . --wheel-dir /temporary/output
```

The observed reference wheel was `generative_spike_sorter_reference-0.1.2-py3-none-any.whl`, 20,361 bytes, SHA-256 `af17e7bc6e380cf5478a9ff7652d02d530b4ec9024dd696b2fc25ccca7220f7c`. This records one artifact, not a cross-host bitwise wheel guarantee. The entire optional research environment and a live T3 application were not exercised.

## Native initializer: separate evidence scope

The first isolated native build attempt failed because the interpreter referenced missing Clang executables. Explicitly selecting installed GCC/G++14.2.0 resolved that compiler probe. The successful build used Python 3.12.16, NumPy 2.3.5, pybind11 2.13.6, setuptools84.2.1 and wheel0.48.0. Its source archive matched the published pinned digest. This establishes that this particular NumPy2/Python3.12/toolchain combination can build and import the native package; it does not qualify every target host.

After optional native installation, reproduce the narrow fixture with:

```bash
python scripts/verify_native_initializer.py --repeats 10 --output runs/native-initializer-smoke.json
```

The script installs/downloads nothing and uses the invoking interpreter for fresh worker processes with recorded thread/hash controls. Exact feature-generation and hashing conventions are in Chapter14 and the script. Ten workers returned identical labels for one well-conditioned 3-by-600 fixture. Full P1 tests on duplicates, rank deficiencies, null/count controls, row ordering and scientific performance remain pending. The SI Python/Numba alternative was inspected as source and included in a metadata-only environment resolution; it was not run or qualified as an initializer.

Third-party source and wheels are not included. Torch and remote-input profiles were not part of the 46-distribution metadata-only resolution. That resolver result is not a portable transitive lock, installed reader test, or evidence that local NCS/NWB adapters are implemented.

## Safeguards exercised

The import negative controls cover direct/transitive and relative dependencies, initializer side effects, aliases, planned module trees and dynamic-import facilities. Static policy does not prove absence of file-based truth access or arbitrary reflection, so the truth-withheld runtime fit remains separate.

The migration tests preserve event centers, fractional offsets and evidence across physical gaps while rejecting malformed clocks, ownership, scope and overwrite attempts. The converter does not validate waveform stencils or implement the production amplitude gauge. New structural contracts reject `amplitude_uv` and partial-reference migration metadata as production events, require positive relative amplitudes and declared unit baselines, and keep initializer identity explicit. Cross-artifact scientific validation remains planned P0-02 work.

Review tests reject starting gated work without approval, incomplete evidence metadata, missing local-NCS input records, silent public-data substitution, malformed task phases, duplicate IDs and cycles. Test approvals are fictional in-memory records only. The validator checks metadata/order; it cannot authenticate human review or inspect the actual recording from a path string.

## Audit artifacts

- `unittest.txt`: final observed 61-test log.
- `package-check.json`: normal development check, pending reviews and absent future modules.
- `schema-validation.json`: structural schema/instance validation scope.
- `native-initializer-smoke.json`: isolated build and original one-fixture repeatability evidence.
- `native-initializer-reproduction.json`: reproduction using the shipped optional probe.
- `optional-resolution-summary.json`: metadata-only local I/O/fallback/dev dependency resolution.
- `metrics.json`, `repeatability.json`, `provenance.json`, `diagnostics.json`, `fixture_manifest.json`, `environment.json`: restricted reference fit and replay evidence.

The source hash recorded for `src/gensort/*.py` is `6ba1e81524ab10697b695075857e27bf713fe403b1d29fc9e5078902429d3af4`. It excludes docs/scripts/build metadata. The delivery manifest covers the handoff payload at packaging time and is intentionally an opt-in snapshot check during development.

## Explicitly unmeasured

Unknown-template discovery; full initializer qualification; C2 PyTorch rendering; temporal AR/full-array covariance fitting; cross-tetrode identity inference; burst-merge efficacy; biological accuracy; independent-simulator generalization; electrode-motion/geometry recovery; waveform/background fitting; calibrated uncertainty; implemented lab/NWB/DANDI readers; Phy/Sorrel integration; long-session memory/resume; GPU/cross-platform determinism; neural training/inference; causal streaming; and real-time throughput.

The T3 action file uses documented fields and parses as JSON. No live T3 session or remote T3 JSON-Schema validation was run. The five local JSON schemas were validated independently.
