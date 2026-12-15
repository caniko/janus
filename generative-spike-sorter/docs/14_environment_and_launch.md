# 14 — Environment selection and launch contracts

Status: v1.2 operational revision, 12 December 2026. Optional dependency declarations and selected direct pins are supplied. They do not constitute a solved transitive environment, implemented reader, or qualified production initializer. The minimal reference still depends only on NumPy and SciPy.

## 1. Install only the profile needed by the task

Use a task environment selected during P0-01. The shipped reference was verified on Python 3.12.16; the project permits Python 3.11 or newer, but optional compiled packages must be qualified on the chosen interpreter/platform. Preserve the existing reference environment while testing a native build or another initializer.

| Extra | Purpose | Direct selected dependencies |
|---|---|---|
| none | Small reference and standard-library unittest suite | NumPy, SciPy |
| `torch` | Planned differentiable renderer/inference | PyTorch 2.15.0 |
| `init` | Native initializer candidate | isosplit5 0.2.3; pybind11 2.13.6 |
| `init-fallback` | Separately identified SI Python/Numba candidate | SpikeInterface 0.106.0 sorting-components extra; Numba 0.68.1; scikit-learn 1.8.0 |
| `io` | Planned local NCS/NWB readers | SpikeInterface 0.106.0; Neo 0.14.6 Neuralynx extra; PyNWB 4.2.0; h5py 3.16.0 |
| `io-remote` | Optional HTTP(S) range readers | remfile 0.1.17; fsspec 2026.9.0 HTTP extra |
| `dev` | Local JSON Schema validation | jsonschema 4.26.0; numerical tests use standard-library unittest |

The named versions have primary release records or are the recorded reference/build versions. They are selected targets rather than claims to be the newest release in every index. SI's inspected 0.106.0 wheel itself requires NumPy 2 and Neo at least 0.14.6. A fallback to NumPy 1.26 inside the same environment would contradict this profile; a distinct legacy environment would need an explicit IPC/data boundary and separate qualification. Sources are listed below.

After creating/activating the selected environment, the minimal install remains:

```bash
python -m pip install -r requirements-reference.txt -e .
python scripts/task.py check
python scripts/task.py test
python scripts/task_readiness.py
```

Install the local reader profile independently of the native initializer, so a native compiler problem cannot block byte-level reader work:

```bash
python -m pip install -e ".[io,dev]" -c constraints-research.txt
python -m pip check
```

For the combined planned core, the extras syntax is:

```bash
python -m pip install -e ".[torch,init,io]" \
  -c constraints-research.txt \
  --build-constraint constraints-research.txt
```

The final command requires a pip version with `--build-constraint`; check `python -m pip install --help` first. With an older pip, use the controlled wheel workflow below rather than assuming ordinary `-c` also constrains an isolated build. Select the appropriate official CPU/device wheel source for Torch during P0-01; adding the extra must not silently choose an unbudgeted accelerator stack. Run dependency resolution and record an installation report/complete lock before calling this environment supported.

Remote reading is separately enabled:

```bash
python -m pip install -e ".[io,io-remote]" -c constraints-research.txt
python -m pip check
```

This profile provides HTTP(S) range access, including eligible S3 object URLs. It does not automatically implement authenticated `s3://` resolution, a DANDI asset-selection client, every Zarr store, or credential management. Add and lock `s3fs`/a DANDI client only if the selected adapter actually needs those interfaces. No dataset is downloaded by installing or importing the sorter. Reader correctness still needs scale, clock, electrode-map, bounded-read and failure fixtures.

### Observed metadata resolution

On the current Linux x86_64 / CPython 3.12 host, pip successfully resolved the `[io,init-fallback,dev]` subset using published binary metadata and the selected constraints. The dry run selected 46 distributions and installed none. This confirms a resolvable metadata set for that subset on this host; it is not an import, reader or fallback qualification result, or a complete portable lock. Torch and remote extras were outside this dry run. Reproduce in a selected task environment with a new report path:

```bash
python -m pip install --dry-run --ignore-installed --no-build-isolation \
  --only-binary=:all: --report runs/optional-resolution.json \
  -e ".[io,init-fallback,dev]" -c constraints-research.txt
```

## 2. Native ISO-SPLIT build control

The exact isosplit5 0.2.3 source archive is pinned by SHA-256:

`583cbb38711363a3d68a0a9ca616917fd2dca7c40978e901ae1168f679d045c2`

It builds C++ extensions through pybind11 and requires a working C++ compiler. Its source build declaration permits old pybind11 versions, while pybind11's documented NumPy 2 support begins with 2.12. This profile selects **2.13.6** and records the actual compiler, Python headers, build backend and built wheel hash. The archive's setup does not itself request NumPy header include directories; do not diagnose every failure as missing NumPy 2 headers. [E14-ISO, E14-PYBIND]

Check both executable availability and Python's configured compiler. A Python built with Clang may retain `clang`/`clang++` in `sysconfig` even on a host that only has GCC. On Linux/macOS, inspect the tools selected by P0-01. When explicitly selecting a different installed compiler, record `CC`, `CXX`, versions and build flags. Windows needs its own compatible compiler profile; do not paste POSIX compiler paths there.

One controlled alternative to isolated build constraints is a dedicated build environment whose build tools have already been installed at the selected versions:

```bash
python -m pip install -c constraints-research.txt setuptools wheel pybind11
python -m pip download --no-deps --no-binary=:all: --no-build-isolation \
  isosplit5==0.2.3 --dest runs/build-inputs
python -m pip hash runs/build-inputs/isosplit5-0.2.3.tar.gz
# Check the printed SHA-256 against the pinned value before proceeding.
python -m pip wheel --no-deps --no-build-isolation \
  runs/build-inputs/isosplit5-0.2.3.tar.gz --wheel-dir runs/wheelhouse
python -m pip install --no-deps --no-index \
  --find-links runs/wheelhouse isosplit5==0.2.3
python -m pip check
```

Use a new per-build directory in actual execution, and install the numerical/runtime dependencies before the final consistency check. `--no-build-isolation` is appropriate here because the dedicated build environment is explicitly provisioned; it is not permission to build against an unknown global environment. The main research installation should consume the qualified wheel rather than rebuilding it with different tools unnoticed. Pip's distinction between runtime constraints and isolated build constraints is documented in [E14-PIP].

### Observed narrow build result

During this revision the pinned source built successfully in a separate environment using Python **3.12.16**, NumPy **2.3.5**, pybind11 **2.13.6**, setuptools **84.2.1**, wheel **0.48.0**, and **GCC/G++ 14.2.0** on Linux x86_64. The first attempt failed because the interpreter referenced absent Clang executables; selecting installed GCC/G++ resolved that specific failure. This was not a NumPy ABI failure.

The resulting wheel's observed SHA-256 was `ab1fbe19e6e3c05e9551ecc01693ab9c2e7f23ee38c8fbd1974c8c3642b5488c`. Ten fresh processes on one fixed, well-conditioned 3-by-600 feature fixture returned identical int32 labels and two clusters. This establishes a build/import and narrow repeatability result on one host. It does **not** complete the duplicate/rank-deficiency/noise/count/row-order checks required by P1-01, qualify another host, demonstrate unknown-template sorting, or validate the combined optional environment. Third-party source and wheels are not redistributed in this package.

After the optional native installation, reproduce that fixture with the installed environment's interpreter:

```bash
python scripts/verify_native_initializer.py \
  --repeats 10 --output runs/native-initializer-smoke.json
```

The output file must be new. This script performs no install/download and launches each worker with its own current interpreter. It sets `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before NumPy/native imports, matching the original ten-process smoke. Other platforms still require their own thread/toolchain audit. The exact feature generator is `default_rng(20261212).normal(size=(3,600))`, followed by subtracting 4 from columns 0–299, adding 4 to columns 300–599, and converting to float64 Fortran layout. Its SHA-256 over little-endian float64 values in Fortran order was `e019f372a52682d65aaf51b02edbf21b1720ae6e12fef0b4b9a1e13ca7056730`; labels hashed as little-endian int32 in C order gave `f3596d4fd7bdc1bb951324bc5dc472fcd074095661b378376a19ec2f35103b0c`. These are observed input/output hashes from the recorded environment, not a cross-version numerical promise.

## 3. An explicit initializer fallback, without silently changing the experiment

The native candidate remains the default. Record a bounded build/qualification attempt. If it cannot build with an available supported toolchain, or fails repeatability/finite-behavior checks, preserve the failure evidence and allow the separately identified SI candidate. Do not repeatedly vary dependencies until a benchmark happens to improve, and do not downgrade the shared NumPy 2 environment silently.

The **inspected 0.106.0 wheel** exposes `IterativeISOSPLITClustering` under method name **`iterative-isosplit`**. Its low-level function is:

```python
from spikeinterface.sortingcomponents.clustering.isosplit_isocut import isosplit
```

That code uses NumPy/SciPy and **Numba**, and follows an ISO-SPLIT 6-derived implementation. It is not a NumPy-only, dependency-free substitute or a guarantee of matching ISO-SPLIT 5 output. The `init-fallback` extra deliberately declares the sorting-components environment; it can include other native dependencies and still needs a compatible Numba/LLVM build. Exact source was inspected in the release wheel, SHA-256 `964de3bd93fafbb89c81c236e9f901a9a2f1e1ca290774a3b1e66659014e3169`. [E14-SI]

Use `initializer_id: si_isosplit_numba_0_106_0` for this candidate and `initializer_id: isosplit5_0_2_3` for the native candidate. Keep the project's detection, stable snippet ordering, whitening and PCA contract unchanged when comparing these low-level clusterers. Running the complete SI iterative pipeline would introduce different feature extraction, splitting, cleaning and merging; that is a separately registered initializer experiment, not an invisible fallback.

The adapter contract must explicitly address these API differences:

| Property | Native isosplit5 0.2.3 | SI low-level isosplit in 0.106.0 |
|---|---|---|
| Input orientation | `[features, samples]`, float64 Fortran layout | `[samples, features]` |
| Public initialization controls | The published Python `isosplit5(X)` wrapper exposes no seed or initial-label keyword | Accepts `initial_labels` and a seed for its optional kmeans initialization |
| Native/default settings found in source | Threshold 1.0; minimum cluster size 10; `K_init=200`; no refinement; 500 iterations per pass | Initial count 200; minimum cluster size 10; threshold 2.0; 500 iterations per pass; default seed unset |
| Result semantics | Initial cluster proposal | Different initial cluster proposal; independently qualified and labelled |

For the SI fallback, supply **deterministic initial labels** to bypass its random kmeans initialization. A proposed fixed parcel initializer uses stable ordered feature rows, first-row initial center, farthest-first additions with lowest-row tie breaks, and nearest-center assignment with lowest-center tie breaks. Set the parcel target to `min(200, max(1, N // 20))`, stop early when no distinct center remains, and preserve duplicate multiplicity. These are engineering starting choices to freeze in the backend manifest. Explicitly set the applicable SI settings above and `seed=0`; seed-setting alone is not the determinism test. Use one worker and recorded BLAS/Numba thread limits. Time-budget the native or JIT call in a worker process so a native abort/hang cannot erase the parent task state.

Both candidates must pass the same Chapter 04 qualification fixtures, including ten fresh-process repeats, canonical reordering, duplicates, rank deficiencies, null/count controls, fixed feature hashes, label canonicalization and finite failure behavior. The broad fallback remains unimplemented/unqualified in this starter. If neither candidate passes, return `unsupported_initializer`, retain unassigned candidates and proceed only with independent authorized tasks. Do not mark P1-01 or Gate A complete from the native build smoke result.

## 4. What P0-01 must record

Record interpreter/build/platform; selected extras; complete resolved runtime and build dependencies; compiler and headers; wheel/source hashes; BLAS/Numba threading; initializer ID and all supported settings; installation report; and the actual import/fixture results. Record network-disabled or missing-wheel outcomes explicitly. A direct-constraint list is not a complete lock, a successful import is not scientific validation, and an isolated optional test environment is not the minimal reference environment.

The reader profile must verify NCS backend import and synthetic byte fixtures independently of native clustering. The remote profile must verify range behavior, timeouts, resource closure, bounded cache policy and immutable asset identity before reading a large object. Remfile's documented disk cache does not automatically evict entries, so the application's cache budget remains mandatory. [E14-REMOTE]

## Primary sources and inspected artifacts

- **E14-ISO:** [isosplit5 0.2.3 release](https://pypi.org/project/isosplit5/0.2.3/). The downloaded archive matched its published digest; `pyproject.toml`, `setup.py`, wrapper and native option header were inspected without changing that source.
- **E14-PYBIND:** [pybind11 2.13.6 release](https://pypi.org/project/pybind11/2.13.6/) and [official NumPy 2 upgrade note](https://pybind11.readthedocs.io/en/stable/upgrade.html#v2-12).
- **E14-PIP:** [pip user guide: build constraints](https://pip.pypa.io/en/stable/user_guide/#build-constraints).
- **E14-SI:** [SpikeInterface 0.106.0 release artifact](https://pypi.org/project/spikeinterface/0.106.0/). Inspected `METADATA`, `sortingcomponents/clustering/isosplit_isocut.py` and `iterative_isosplit.py` from the exact published wheel; source inspection is not an installed fallback test.
- **E14-IO:** [PyNWB 4.2.0](https://pypi.org/project/pynwb/4.2.0/), [h5py 3.16.0](https://pypi.org/project/h5py/3.16.0/), [Neo 0.14.6](https://pypi.org/project/neo/0.14.6/). Their individual release records do not establish that the combined profile has been installed or its adapters implemented.
- **E14-REMOTE:** [remfile 0.1.17](https://pypi.org/project/remfile/0.1.17/), [fsspec 2026.9.0](https://pypi.org/project/fsspec/2026.9.0/).
- **E14-NUMBA:** [Numba 0.68.1](https://pypi.org/project/numba/0.68.1/), [scikit-learn 1.8.0](https://pypi.org/project/scikit-learn/1.8.0/).
- **E14-BUILD:** [setuptools 84.2.1](https://pypi.org/project/setuptools/84.2.1/), [wheel 0.48.0](https://pypi.org/project/wheel/0.48.0/).
