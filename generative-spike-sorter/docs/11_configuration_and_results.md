# 11 — Configuration, commands and output contracts

## Two explicit configuration generations

`configs/smoke.json` is executable by the supplied reference. The research examples have `schema_version: 2` and `implementation_status: proposed`. They describe the future API and are **not accepted** by the present `gensort demo/fit` commands. Do not feed a future example to the reference and then remove unsupported keys until it appears to work.

The production parser must reject unknown keys, nonfinite numeric values, inconsistent units/shapes, negative rates/precision, invalid bounds and incompatible model/geometry choices. It must report a path-specific error. New configuration semantics require a version and explicit migration.

## Executable reference commands

```bash
python scripts/task.py test
python scripts/task.py check
python scripts/task_readiness.py
python scripts/task.py demo --output runs/example
```

After installation, or with `PYTHONPATH=src` in a POSIX shell:

```bash
python -m gensort fit \
  --recording runs/example/recording.npz \
  --templates runs/example/templates.npz \
  --config configs/smoke.json \
  --output runs/refit
```

The `fit` command does not accept a truth file. It requires the supplied dictionary and channel noise scales in the native fixture. The demo generator uses a recorded seed; the solver itself does not use a random-number generator. Every output directory must be new.

| Reference key | Default | Meaning |
|---|---:|---|
| `max_events` | 64 | Maximum event insertions; exhausting it is reported |
| `min_gain` | 40.0 | Minimum conditional Gaussian loss improvement; uncalibrated |
| `refractory_ms` | 0.6 | Hard same-unit candidate exclusion interval in physical time |
| `refinement_sweeps` | 3 | Conditional amplitude/fractional-time sweeps |
| `min_valid_fraction` | 0.85 | Required observed sample/channel fraction over the padded stencil |
| `fractional_tolerance` | 1e-8 | Optimizer tolerance in samples, not measured timing precision |

The reference objective is the weighted Gaussian residual term, with supplied noise scales, a gain threshold and an event cap. It is not the complete MAP objective in the mathematical specification. Reference amplitude is nonnegative without a configurable finite upper bound. Integer centers remain fixed during fractional refinement; boundary recanonicalization is future work.

## Reference native files

| File | Content |
|---|---|
| `recording.npz` | Float64 µV samples, Boolean validity mask, per-channel noise scales, rate, segment storage intervals and clock origins; ordinal fixture channel IDs |
| `templates.npz` | `[units,support_samples,channels]` templates, unit-L2 normalization, fixed axes/gauge marker |
| `truth.npz` | Demo-only synthetic truth, never a fit input |
| `events.npz` | Fitted labels, continuous times/amplitudes and conditional leave-one-out evidence |
| `diagnostics.json` | Objective history, stop reason, implemented limits and uncertainty status |
| `provenance.json` | Source/input hashes, configuration, runtime versions and capability flags |
| `fixture_manifest.json` | Demo generator, seed, duration/rate and scope |
| `metrics.json` | Demo-only independent evaluation after fitting |

NPZ loading uses `allow_pickle=False`. The native fixture is intentionally narrow; it is not a substitute for a versioned lazy lab-recording manifest. In particular, arbitrary channel IDs are not supported by the v1 fixture contract and must be rejected rather than ignored.

### Reference event table

`unit_id` and `sample_index` are int64. `fractional_offset`, `amplitude_uv` and `time_seconds` are float64. `segment_id` identifies a segment-array row. `confidence_status` is `uncalibrated`. The optional `conditional_leave_one_out_delta_nll` is the loss increase from removing one fitted event **with the other fitted parameters held fixed**. It is not nuisance-refitted profile evidence and is not a probability.

The reference's `sample_index` is **storage-global**, even when a physical time gap separates adjacent stored segments:

```text
local_index = sample_index - segment_start[segment_id]
time_seconds = segment_start_time_seconds[segment_id]
             + (local_index + fractional_offset) / sampling_rate_hz
```

Production schema v2 **requires segment-local indexing and the unit-baseline amplitude convention together** from P0-02 onward. The storage-global rule above is confined to the frozen v1 reference and its explicit `gensort.legacy_v1` ingress adapter. Production `sample_index` must never accept a storage-global value based on a heuristic. Full precision timestamps remain canonical for clock-aware export; integer curation formats need sidecars.

Reference stop reasons are `gain_below_threshold`, `refined_gain_below_threshold` and `max_events_reached`. A fully masked or too-short input currently returns no events under the gain-threshold reason; a richer insufficient-data reason is a target requirement. The stored events are dictionary labels without persistent event UUIDs or unit lineage.

## Proposed production command surface

The following is a design contract, **not executable in this starter**:

| Command | Intended behavior |
|---|---|
| `gensort inspect --manifest ...` | Validate input units, clocks, groups, masks and supported adapter |
| `gensort sort --config ... --output ...` | Unknown-template deterministic sorting with explicit model capabilities |
| `gensort resume --run ...` | Continue from a compatible validated checkpoint |
| `gensort evaluate --result ... --truth ...` | Independent truth/metrics path; cannot modify the fit |
| `gensort report --run ...` | Produce time-stratified diagnostic summary |
| `gensort export --run ... --format nwb|phy|spikeinterface` | Write a versioned view plus canonical sidecars |
| `gensort train-initializer --manifest ...` | Optional gated P6 training |

Do not return a successful stub for an unimplemented command. Require an explicit error/capability listing until it exists.

## Proposed result directory

Use a small JSON manifest plus typed columnar/numerical arrays. NPZ is sufficient for small prototypes; a chunked array store or Parquet can be chosen after access patterns are measured. Keep scientific semantics independent of the container.

| Artifact | Required fields |
|---|---|
| `run.json` | Schema, `amplitude_convention: relative_to_unit_baseline`, status, requested/processed intervals, hashes, versions, input transforms, model/optimizer IDs, capabilities, limitation flags |
| `events` | Persistent ID, unit ID, segment/clock ID, segment-local `sample_index`, `fractional_offset`, seconds, positive dimensionless `amplitude_rel`, linked unit/template version and gauge, status, candidate provenance |
| `units` | Persistent ID, anchor/home group, immutable acquisition `group_ids`, `support_channel_ids`, waveform versions, positive `baseline_amplitude_uv`, `amplitude_gauge_id`, `reference_grid_id`, calibration support/status, quality diagnostics, lineage, supported observation intervals |
| `alternatives` | Event-component ID, joint hypothesis ID, constituent events/assignments, score type/value, null/unresolved status |
| `uncertainty` | Approximation method, conditioning, calibration ID/domain, probability or score semantics, detection coverage limits |
| `motion` | Relative reference frame, parameters/knots/units, identification status, stiffness/temporal priors, uncertainty/sensitivity |
| `diagnostics` | Objective components, residual summaries, budget/stop reasons, masks, failures, time-stratified metrics |
| `curation` | Automated origin, edits, lineage, event mapping and export losses |

Separate `confidence_kind: none|objective_delta|approximate_posterior|calibrated_probability` from `confidence_value`. For a scalar posterior value, declare the event whose probability is being estimated and what was conditioned on. Marginal confidence is not a substitute for joint overlap hypotheses.

## Schema and compatibility policy

The five local JSON Schemas are initial contracts for the implementing agent:

| Schema | Scope and supplied example |
|---|---|
| `schemas/research_config.schema.json` | Proposed research configuration; tetrode and dense examples in `configs/` |
| `schemas/run_manifest.schema.json` | Proposed production run metadata, including the amplitude convention |
| `schemas/backlog.schema.json` | Dependency/acceptance structure in `planning/backlog.json` |
| `schemas/production_event.schema.json` | Minimal **active assigned/provisional** production-v2 row; `configs/production_event.example.json` |
| `schemas/production_unit.schema.json` | Minimal production-v2 unit baseline/gauge row; `configs/production_unit.example.json` |

The `dev` extra installs the pinned `jsonschema` validator for local schema definition/instance checks; install it using the constrained environment instructions in Chapter 14. These schemas define serializable structure, not the entire scientific validator. In particular, the active-event row schema deliberately does not describe unresolved/null events or the complete alternatives table. Event/unit version joins, existence and content of referenced calibration/grid records, finite numerical values at the Python boundary, segment bounds, clock equivalence, channel-group consistency, shape normalization, geometry identifiability and calibration domains require Python validation and meaningful fixtures. The illustrative production pair declares a reference baseline; its placeholder calibration reference is not measured scientific evidence.

Preserve unknown optional export metadata only when its schema says it is safe; never silently ignore an unknown input unit or timing convention. Each adapter identifies the external version tested. A source change that affects raw bytes, ordering or clock reconstruction invalidates derived caches.

## User-facing report defaults

Lead with processed duration/channel groups, completed versus incomplete status, supported model, event/unit counts and uncertainty coverage. Include residual/error strata and recorded limits. Provide export paths and a reproducible command. Hide low-level optimizer details behind an optional diagnostic section, but never hide warnings that change scientific interpretation.

No result should say "99% certain" based only on a large residual improvement or a narrow local Hessian. An uncalibrated reference run should say exactly that, as this starter does.

## Checked legacy event migration

The package retains the narrow event-table migration introduced in v1.1:

```python
from gensort.io import load_recording
from gensort.legacy_v1 import migrate_events_v1

recording = load_recording("runs/example/recording.npz")
events = migrate_events_v1(
    "runs/example/events.npz", "runs/example/events-v2.npz", recording
)
```

The destination must not exist. The adapter checks segment ownership and the source event's physical time before subtracting the correct segment storage origin. It preserves fractional offsets, extra evidence fields and the reference amplitude gauge. Its output explicitly says `migration_scope: reference_v1_fixture_only`, `sample_index_scope: segment_local`, `amplitude_gauge: unit_l2_norm` and `amplitude_unit: uV`. This is an event-center/time mapping adapter, not a complete production result loader: it does not validate the whole waveform stencil, recover hardware calibration or verify a template bank. The production-v2 parser must reject this `migration_scope` as an incomplete conversion even though its coordinate schema number is 2. P0-02 also requires the production amplitude contract below; renaming `amplitude_uv` would be incorrect. This helper remains a compatibility artifact and is not evidence that P0-02 is complete.

## Production v2 requires time and amplitude semantics together

Required event fields include segment-local `sample_index`, `fractional_offset`, `amplitude_rel`, and a stable unit/template-version link. The unit stores `baseline_amplitude_uv`; the run/config declares `amplitude_convention: relative_to_unit_baseline`. Active assigned events require strictly positive finite relative amplitude and baseline. Unresolved/null records use explicit status and null amplitude; zero-amplitude legacy events require an explicit inactive exclusion record or failure. Production `amplitude_uv` is forbidden rather than accepted as an alias.

The following is an illustrative fragment of the **proposed** contract, not an executable result from this starter:

```json
{
  "schema_version": 2,
  "amplitude_convention": "relative_to_unit_baseline",
  "unit": {
    "unit_id": "unit-7",
    "template_version": "template-7-v1",
    "baseline_amplitude_uv": 20.0,
    "amplitude_gauge_id": "unit_l2_reference_grid_median_log_v1",
    "reference_grid_id": "grid-7-v1"
  },
  "event": {
    "unit_id": "unit-7",
    "template_version": "template-7-v1",
    "segment_id": "segment-1",
    "sample_index": 120,
    "fractional_offset": -0.25,
    "amplitude_rel": 1.5
  }
}
```

The linked unit additionally records calibration support, event eligibility, baseline status, and the complete grid/domain declaration. In the fixed reference representation this example renders the same voltage as legacy `amplitude_uv=30` multiplying the same unit-L2 template: `1.5 * 20 * shape = 30 * shape`. The baseline is the voltage coefficient scale under the recorded discrete reference-grid norm, not peak µV. The voltage-valued field already includes that baseline, so its rendering form is `amplitude_rel * field`.

P0-02 acceptance requires a full production event/unit round trip; rejection of mixed time/amplitude conventions; positive-domain and missing-baseline controls; declared calibration/gauge provenance; and a voltage-preserving scale conversion on one frozen waveform/observation representation. Test baseline rescaling together with event amplitudes, bounds and uncertainty, including cross-unit-version rejection. Separately test any linear-to-C2 coefficient conversion over fractional phases; it is not an exact amplitude change of variables. Production conversion is still to implement, and the coordinate-only `legacy_v1` helper must remain labelled as such.

## Required research configuration


These are proposed starting settings, not measured optimum values. The reference CLI does not implement them. `constraints-research.txt` selects the research targets and optional dependency profiles; P0-01 must resolve a complete target-platform lock and P1-01 must qualify the clustering build. Exact source/release evidence and unresolved comparator versions are recorded in Chapters 01, 05, 06 and [14_environment_and_launch.md](14_environment_and_launch.md).

The native initializer remains `isosplit5_0_2_3`. Chapter 14 permits a separately identified `si_isosplit_numba_0_106_0` candidate only through explicit selection after a bounded native build/qualification failure, with the same project feature contract and required determinism/scientific tests. The `init-fallback` extra supplies that optional environment. It is a Python/Numba candidate with its own dependencies, not a dependency-free drop-in or permission to replace the entire feature/split/merge pipeline silently. Record `initializer_id`, pinned backend settings and failure/qualification evidence; if neither candidate qualifies, report the unsupported initializer rather than mark the milestone complete.

| Contract | Required initial behavior |
|---|---|
| Event clock | `event_index_scope: segment_local`; stable segment/clock IDs; explicit fractional offsets |
| Event amplitude | `amplitude_convention: relative_to_unit_baseline`; positive event `amplitude_rel` and unit/template-version `baseline_amplitude_uv`, with reference-grid and calibration gauge metadata |
| Timing renderer | `cubic_bspline_c2`; zero-extended compact basis and coefficient convention from Chapter 02, tested at integer knots and support edges |
| Proposal clustering | Whitened sign-canonicalized PCA, at most eight dimensions, then the pinned native ISO-SPLIT candidate or explicitly selected/qualified Chapter 14 fallback; record the exact backend settings and initializer ID |
| Initial detector/snippets | Absolute z threshold 5, ±1 ms support, at most 20,000 evenly ranked training snippets per acquisition group, minimum accepted cluster support 20 |
| Temporal noise | Stable coordinate-wise AR, initial order 4, development grid `[0,1,2,4,8]`, common eight-sample conditional prefix |
| Noise resets | Gap or observed-channel-set transition; full observed covariance submatrix on each fixed-mask run |
| Spatial noise | Robust positive-definite shrinkage of full-array innovations; dense statistical coupling is distinct from unit identity and mechanical contact edges |
| Operator order | Observation transform, including any fixed reference-subspace reduction, then AR innovations, then spatial whitening, identically on data and total predicted voltage |
| Cross-group candidates | Cross-triggered averages and high-pass residual correlations propose a joint fit; held-out evidence and negative controls are mandatory for shared identity |
| Burst candidates | Asymmetric 2–10 ms CCG plus footprint similarity proposes a merge; recompute histories in every hypothesis; CCG alone cannot accept it |

Candidate AR orders share the same retained observations and conditioning horizon for comparisons. Freeze noise parameters for a candidate comparison; estimate from masked background, then test residual temporal and cross-lag structure. Per-channel AR followed by instantaneous spatial covariance is a limited noise family, not a proof of complete temporal independence. An exact reference null space must first be removed through fixed independent fitting coordinates; an AR coordinate then need not correspond to a physical channel. Uncertainty remains restricted until the actual residual diagnostics and coverage tests support it.

## Task readiness and human review records

`python scripts/task_readiness.py` lists tasks whose dependencies and review gates allow them to start. `python scripts/task_readiness.py --check P2-05` exits nonzero while Gate A is pending. `python scripts/task.py check` validates the same contract; a valid initial handoff has pending reviews and still passes the package check.

Gate A requires P1-02 and P1-03 including an actual ten-second NCS inspection. Gate B requires the integrated P2-03 packet. Only the user's actual review can authorize the next stage. The agent may record that decision afterward in `planning/review_gates.json`: `status` and `decision` set to `approved`, `review_kind: human`, the reviewer and timezone-aware decision time, an actual authorization reference, a list of evidence `{path, sha256}` entries, and the reviewed source snapshot's SHA-256. Never fill these fields from a test result or an agent review.

The helper validates metadata and execution order; it cannot authenticate a person, inspect scientific merit, or prove artifact availability from a JSON path. Preserve the reviewed packet and source snapshot, verify their hashes when preparing the review, and retain later change history. A source change that invalidates a reviewed scientific conclusion needs renewed user review; routine later-stage source changes do not silently relabel the old snapshot as newly approved.
