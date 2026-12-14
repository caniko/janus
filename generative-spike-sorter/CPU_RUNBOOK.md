# CPU engineering prototype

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
channel positions and a continuous valid segment. The optional Sorrel
integration test uses `requirements-sorrel-linux-x86_64.txt` in an isolated
target directory. Do not install the unrelated `sorrel` distribution.

## Qualification

`verification/p407.json` records two fresh synthetic runs, each resumed,
with 540 events over 98,304 frames and a gap. `verification/gin_session_407.json`
records the real input: two abstentions and two processed segments with zero
selected events. The independent report `verification/p406.json` shows a
substantial identity regression. No paired recording or complete operator
linear-track/sleep session was available. This is a local engineering
prototype, not a validated sorter or a recommendation for biological use.
