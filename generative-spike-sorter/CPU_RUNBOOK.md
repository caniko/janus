# CPU engineering prototype

**ADR-32: do not ship. Sealed v6 is FROZEN (0/4 independent sessions
verified).** Use only approved inputs. Do not stage unopened recordings
or access their references. Keep `varying_cross=False`, closed experiments
and P6 off. No local MATLAB or unofficial KIASORT.

## Local CPU environment

Run from the sorter directory. Linux x86-64, CPython 3.12.13. Supply the
qualified `isosplit5` wheel in `runs/wheels` as described in the environment
record. The lock checks its digest. A different native build requires new
qualification. These commands use the existing qualified pip as installer.

```bash
.venv/bin/python -m venv --without-pip runs/cpu-release-env
.venv/bin/python -m pip --python runs/cpu-release-env/bin/python install --no-deps --only-binary=:all: --require-hashes -r requirements-linux-x86_64-cp312.lock
.venv/bin/python -m pip --python runs/cpu-release-env/bin/python check
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
runs/cpu-release-env/bin/python tests/test_cpu_app.py
runs/cpu-release-env/bin/python scripts/sort_ncs.py --ncs data/gate_a/ncs/CSC{1,2,4,5}.ncs --group CSC --clock gin-574 --output runs/first-session
```

Use Bash for the brace expansion. Choose a new output directory. To recover,
repeat the exact sort command with `--resume`. Never resume after changing
the files, channel order, source code, environment or options. Use another
directory instead. Interrupted core files are not completed results.

The command expects four synchronized NCS channels. The group is an
acquisition label, not evidence of physical geometry. Input polarity is
unchanged. Adaptation uses up to 320,000 frames from each segment. The
solver freezes that provisional bank and a conditional AR4 noise model,
then fits bounded times and amplitudes in overlapping windows. It uses no
training weights or truth. It does not infer motion or stitch across gaps.

`--shared-transient` lets every hypothesis, including the null, fit the
same voltage on all contacts. Check core `trace` flags for
`ambiguous_shared_transient`. They retain joint spike and pickup alternatives
instead of counting the disputed spikes. This option cannot recover a pulse
that never reached the candidate bank. It does not estimate contact delays.

For synchronized wideband blocks, use `inference.wideband.spike_band` then
`inference.wideband.production`. Multiple groups enable full-ring innovation
matching, cross-group support and provisional spatial splits. A split needs
predictive gain in both time directions and repeated sub-millisecond conflicts
between modes. It partitions a train without changing the voltage fit. The
parent and both child IDs remain in the discovery diagnostics. A mode need
not correspond to a distinct cell. Set `shared_transient=True` to opt in.

If a delayed cross-group waveform resembles a sum of two independently
observed local templates, the solver can test that pair alongside the
single waveform. Search `collision_pair` in discovery diagnostics for
the proposed origins and offsets, and in refinement alternatives for
the scored replacement when both candidates survived matching.

If the centered partner is missing, the solver checks each group's
peaks separately. Both peaks must reproduce the direction and timing
of the delay. `reserved` in the refinement trace links a provisional
partner to its compound. A `local_pair` alternative can replace that
compound only if it wins on the full recording channels. The reserved
partner cannot fire alone. Use `scripts/benchmark_ring.py sources SEED`
on the staged Montague recording to compare the two searches.

`config.json` records input digests, code and environment. Each segment's
manifest has the bank and noise fit. Core records contain selected events,
rejected alternatives and objective traces. JSON records use a checksum
envelope with a `data` field. `run.json` lists all segments. Exit 2 with
`incomplete_abstentions` means at least one segment lacked a supported bank
or noise fit. Check the per-segment status. Zero events is not evidence of
silence. No result is a calibrated probability or validated biological ID.

The NWB and Phy exporters are separate Python APIs. Phy requires measured
channel positions and a continuous valid segment. Published `sorrel-ephys==0.6.0`
is pinned in `pyproject.toml` (`[project.optional-dependencies].sorrel`) and
`requirements-sorrel-linux-x86_64.txt` for `janus-bundle/v1` and `janus-refit/v1`.
Do not install the unrelated `sorrel` distribution. Frozen legacy P4-05
`tests/test_phy.py` remains isolated on `runs/sorrel-051` (`0.5.1`, pinned in
`requirements-sorrel-legacy-phy-linux-x86_64.txt`) because Sorrel `0.6.0`
rejects ambiguous equal-frame Phy splits (`89cd889e`) and removes empty merge
sources (`922e31ab`).

## Regression gate

Use the research `.venv` described in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md)
and provision all three hash-verified targets on a clean checkout before running
the zero-skip gate:

```bash
.venv/bin/python -m pip install --no-deps --require-hashes -r requirements-sorrel-linux-x86_64.txt
.venv/bin/python -m pip install --no-deps --target runs/sorrel-051 -r requirements-sorrel-legacy-phy-linux-x86_64.txt
.venv/bin/python scripts/provision_comparators.py
.venv/bin/python scripts/task.py test
```

The launcher prefers `.venv`, adds `src` to the import path, verifies that both
the installed `sorrel-ephys` distribution and native binding report `0.6.0` and
that `runs/sorrel-051` provides `0.5.1`, runs the full pytest suite against
clean `sorrel-ephys==0.6.0` without `SORREL_BUNDLE_WHEEL`, and runs frozen
legacy `tests/test_phy.py` against isolated `runs/sorrel-051`.

ADR-32 requires at least 162 passes and no failures, errors or skips.
This tests the software, not biological performance.

## Curation bundle

Run this synthetic example from the sorter directory with the research
environment (the fixture uses Torch). Choose a new output directory.
The installed command is `gensort-bundle`. The module form also works
from a source checkout.

```bash
export PYTHONPATH=src:.
factory=scripts.generate_sorrel_fixture:make_fixture
.venv/bin/python -m gensort.bundle_cli export runs/example-bundle --factory "$factory"
.venv/bin/python -m gensort.bundle_cli validate runs/example-bundle
.venv/bin/python -m gensort.bundle_cli import runs/example-bundle --factory "$factory"
```

Export and import execute a trusted zero-argument `module:callable` that
returns a native fit or tuple of fits and the corresponding blocks.
Never use code supplied with a bundle. Validation checks immutable files,
not the journal or publisher identity. Import requires the original fit,
reads `curation_journal.jsonl` by default (or `--journal PATH`) and prints
JSON without writing back. Import applies validated `ApplyRefitPatch`
commands directly. A matching patch immediately after a physical request
satisfies it. Unpatched requests fail unless you pass
`--allow-deferred-physical` to run local refits. The report lists these
requests in `deferred_physical` and their generated `ApplyRefitPatch`
commands in `refit_receipts`. The Python `import_curation` API can use
native `blocks` or, if omitted, the bundle's spike-band voltage.

For interactive local refits, use
`gensort refit-serve <bundle_dir> [--stdio | --socket <path>]` or
`python -m gensort.refit_rpc <bundle_dir> [--stdio | --socket <path>]`.

## Opened receipt checks

`scripts/check_adr32.py` reads metadata, not recordings. Start with one
opened ownership report to see blockers. Use `--help` for the required
fields. The second form shows all inputs, not an available passing run.

```bash
python3 scripts/check_adr32.py first.json
python3 scripts/check_adr32.py first.json --repeat second.json \
  --kiasort official-first.json official-second.json --evidence evidence.json
```

Use separate single-thread CPU reports with matching prediction digests
and primary counts. `--kiasort` takes two opened receipts from
`scripts/kiasort_handoff/ingest_kiasort.py`, not raw MATLAB exports.
The checker verifies the panel, per-recording reference digests, pinned
profile (`adr33_30_chunks` under ADR-33 Path B for the opened 16 only),
provenance and repeat agreement. The old diagnostic cannot qualify, and
sealed ingestion requires a separate human-approved authorization.

Exit 2 means invalid input. Exit 1 lists blockers. Exit 0 means only that
the opened receipts meet the bar. Evidence ties the reports to test counts,
control parity and the required Gemini 4 Neon (high) literal candidate-diff
review with `VERDICT: APPROVE`. It is an attestation, not a signature.
The checker always reports `ship: false` on a valid report.

## Qualification

`verification/p407.json` records two fresh synthetic runs, each resumed,
with 540 events over 98,304 frames and a gap. `verification/gin_session_407.json`
records the real input: two abstentions and two processed segments with zero
selected events. The independent report `verification/p406.json` shows a
substantial identity regression. That test lacked paired data and a
complete operator linear-track/sleep session. Later paired evaluations
failed both v5 tiers. All 16 opened recordings are development data.
The [ADR-32 decision](docs/12_decisions_and_risks.md#adr-32--require-one-biological-comparison-and-a-margin-before-v6)
requires official KIASORT and a separate blind panel. A successful opened
check would allow preregistration only, not staging or release.
