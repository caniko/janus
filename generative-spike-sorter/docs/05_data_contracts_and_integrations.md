# Data contracts and recording integrations

Status: implementation specification. The shipped code is a NumPy/SciPy reference for a native synthetic fixture with supplied templates. It does not implement the adapters below. **P1-03 brings bounded local readers forward**, including local NWB, and depends on P0-02's recording/time contract. P4-03 is the later session-robustness and export follow-up. Remote DANDI/S3 access is a separately enabled adapter. Resolve and lock compatible optional environments; the reference install remains small.

## 1. Design decisions

Keep acquisition, sorting, and downstream physiology as separate, traceable data products. Open the source read-only. Save hashes, transformation history, sample validity, clock mapping, and channel identity before fitting. Every derived array must be recoverable from a source interval and a recorded transform. A sorter residual is a model diagnostic; it must not silently replace the recorded LFP or become the input to sharp-wave ripple analysis.

Gate A requires a permission-cleared, actual ten-second Neuralynx **NCS** clip from one four-channel tetrode and a CPU review. P1-03 also implements a local NWB `ElectricalSeries` reader with explicit electrode selection and independent fixtures; NWB input is not postponed to an export milestone. An NWB or synthetic fixture does not replace the required NCS clip without an explicit user-approved change to that gate. Open Ephys session support follows in P4-03. Later add multiple tetrodes with explicit group geometry and shared acquisition provenance. A high-density probe enters after the chunking and memory gates. Group boundaries describe acquisition/mechanics and do not by themselves prohibit an evidence-supported joint fit across groups.

The production contracts below deliberately retain information that some exchange formats cannot represent. Exporters produce a compatible view plus a lossless sidecar; no exporter becomes the authoritative scientific result.

## 2. Canonical recording contract

Use a versioned manifest and a lazy reader. **The canonical target contract is schema v2**; it requires both segment-local event coordinates and the production amplitude convention below. The supplied native fixture/result reference remains schema v1. Its existing coordinate-only legacy adapter is an intermediate artifact, not full production promotion. This table describes the target contract.

| Field | Type / units | Invariant and purpose |
|---|---|---|
| `schema_version` | integer | Production value `2`; explicit migration boundary; unsupported major versions fail. |
| `recording_id` | stable string | Independent of absolute filesystem path. |
| `source_files` | list of URI/path, byte length, hash, hash scope | Record whether a hash covers all bytes, metadata, or sampled blocks. Never label sampled hashing as a full checksum. |
| `channel_ids` | distinct strings, length C | Preserve acquisition identity separately from positional array indices. |
| `group_ids` | strings, length C | Tetrode/shank membership; grouping is recorded, never inferred from contiguous file numbering. |
| `nominal_position_um` | optional [C, 3] float64 | Measured/design geometry with coordinate frame and uncertainty; unknown stays unknown. |
| `gain_uV_per_count` | [C] float64 | Exactly one documented physical conversion from source counts. |
| `offset_uV` | [C] float64 | Applied once after multiplication. Preserve source polarity separately from visualization conventions. |
| `segments` | ordered segment manifests | Each segment has a unique ID, frame count, native clock ID, and source interval; row indices start at zero within that segment. |
| `nominal_fs_hz` | positive float64 per segment | A stated hardware rate; it is not permission to erase a discontinuity. |
| `time_map` | regular or explicit | Source sample coordinates to a session reference clock, with synchronization quality. |
| `validity` | interval masks plus optional channel masks | Dropouts, saturation, filter transients, and absent channels remain distinguishable. |
| `transforms` | ordered records | Referencing, filtering, resampling, whitening, and their boundary policies. |
| `channel_role` | neural / reference / ADC / auxiliary | Non-neural channels are not automatically fed into a neural template fit. |

A read returns `voltage_uV[T, C]`, `valid_mask[T, C]`, `segment_id`, a segment-local frame interval `[start, stop)`, the selected channel IDs, and its `TimeMap`. Use float64 for the scientific CPU reference and optimization checks. A later float32/GPU path has separate numerical tolerances. The API must not allocate the entire recording to answer a short read. Its documented buffer lifetime must prevent a returned view from outliving a closed HDF5/file handle or changing under another worker; use an owned bounded buffer at the fitting boundary.

Physical conversion is

\[
y_{ic}^{\mathrm{uV}} = x_{ic}^{\mathrm{counts}} g_c^{\mathrm{uV/count}} + o_c^{\mathrm{uV}}.
\]

Reject missing, nonfinite, zero, or ambiguous calibration unless the run explicitly selects a dimensionless-counts mode. Such a diagnostic run cannot report calibrated amplitudes in microvolts or emit the production-v2 amplitude contract requiring `baseline_amplitude_uv`; it needs a separately labelled counts-domain artifact until calibration is available. A known inversion is an explicit transformation; do not guess polarity from spike appearance.

Keep `raw`, `sorting_view`, and `lfp_view` references separate. If fitting a filtered or whitened view, apply the same linear transform to the predicted voltage and account for the resulting noise model. Label that objective as a transformed-voltage objective. A claim of broadband voltage reconstruction requires evaluating the appropriate broadband forward model against held-out broadband samples.

## 3. Time representation, gaps, and resets

An event needs both an exact acquisition reference and continuous timing:

| Field | Meaning |
|---|---|
| `segment_id` | Identifies one clock-consistent, contiguous fitting interval. |
| `sample_index` | Schema v2: zero-based integer row within `segment_id`; never a storage-global row or a hardware counter. |
| `legacy_storage_sample_index` | Optional provenance from a schema-v1 import; never used as the canonical event coordinate. |
| `fractional_offset` | Fractional row displacement under the renderer's documented convention. |
| `event_time_source_s` | Continuous time on the native source clock. |
| `event_time_session_s` | Float64 seconds on the documented session reference clock, if synchronized. |
| `source_sample_number` | Optional original hardware counter; useful across separately saved recordings. |
| `time_uncertainty_s` | Timing uncertainty when quantified; null otherwise. |

The normalized representation is `q = n + delta`, `n = floor(q + 0.5)`, `delta in [-0.5, 0.5)`. For regular schema-v2 segments, physical time is `segment.start_time_seconds + (sample_index + fractional_offset) / fs`. Normalize at serialization, then validate interval/support eligibility; test exact ties, negative offsets, and segment ends. An explicit time map interpolates **within one continuous interval** and never across a dropout, reset, unsynchronized stream boundary, or sample-rate change. A nearest-sample exchange format does not erase `delta` in the canonical result.

The legacy importer must require `schema_version=1`, preserve the original manifest and its hash, and compute `v2.sample_index = v1.sample_index - v1.segment.start` with the fractional offset unchanged. Its checks compare physical times before/after conversion, validate segment membership and range, and reject an absent or ambiguous segment map. V1 reference time remains `segment.start_time_seconds + (sample_index - segment.start + fractional_offset) / fs`. Do not relabel an existing v1 file as v2 or infer its convention from numeric values. A later storage concatenation is an implementation detail behind the reader.

Do not concatenate pre-sleep, linear-track, and post-sleep recordings into a fictitious uninterrupted clock. Represent behavioral epochs on the common session clock if synchronization evidence supports it. Otherwise retain separate clock IDs and mark the alignment unknown. Unit identity across these intervals is a model/linking decision, not a result of placing files next to each other.

P1-03 minimum gap policy, extended to complete sessions in P4-03:

1. Detect counter discontinuities, nonmonotone times, partial records, and changed calibration/rate.
2. Split on a reset or unresolved timing inconsistency. Preserve the reason and source offsets.
3. Keep missing intervals missing. Do not zero-fill them as observed voltage.
4. Mask filter transients at both sides of each gap. Generate halo reads only inside a valid interval.
5. Estimate no spike whose support contains too little valid evidence; emit an excluded-interval record.
6. Link units across gaps using explicit evidence and allow `identity_unresolved`. Do not treat the absence of spikes in a gap as silence.

Acquisition time and session synchronization are different. Small differences between synchronized timestamps and `1/fs` can reflect clock mapping. A reader must distinguish missing acquisition samples from a clock correction rather than treating every floating-point deviation as a dropout. Persist the original counters and timestamps so this choice remains auditable.

## 4. Native recording formats

### Open Ephys Binary

Official documentation describes channel-interleaved little-endian int16 continuous data, channel calibration in `structure.oebin`, and, for GUI >=0.6, int64 `sample_numbers.npy` plus float64 seconds in `timestamps.npy`. Older filenames have different meanings. Headstage scaling yields microvolts while ADC scaling may yield volts. Recording stop/start preserves acquisition counters; stopping acquisition creates a new experiment and resets them. These are format/version facts, not heuristics. [D1–D3]

Required adapter behavior: select the exact Record Node, experiment, recording, and stream; inspect source version and channel role; validate array lengths and byte layout; retain synchronization metadata; and reject ambiguous stream selection. Do not read an arbitrary `continuous.dat` as an isolated self-describing recording. Write small fixtures for both older and newer clock conventions without requiring redistributable animal data.

### Neuralynx

The vendor specification gives NCS a 16 KiB header followed by records with a microsecond timestamp for the first sample, channel identifier, rate, valid-sample count, and storage for 512 int16 samples. Only the valid prefix contributes observations. The file is not limited to 512 samples. NTT stores thresholded four-channel waveform snippets rather than the continuous signal. [D4] The vendor's calibration example applies `ADBitVolts` as volts per count. [D5]

Accordingly set `gain_uV_per_count = 1e6 * ADBitVolts` when that field is the verified source conversion. Audit whether the chosen reader already scales or applies channel inversion. Trim padding before frame accounting; derive within-record sample times from that record's rate; and verify cross-record continuity with a documented timestamp-rounding tolerance. Keep the mapping from output frame to file, record, and within-record offset.

NTT-only mode must be labeled **snippet-only curation/import**. It cannot provide an exhaustive raw-voltage likelihood, recover subthreshold spikes absent from the acquisition snippets, or fairly establish whole-recording detection recall. Prefer NCS for this project. NEV/TTL and behavioral files are auxiliary clock/epoch inputs, not spike labels.

### SpikeInterface boundary and comparison wrappers

The implementation target is **SpikeInterface 0.106.0**, released 13 November 2026. Its core provides lazy, per-segment recording access and calibrated `get_traces(..., return_in_uV=True)` reads. The 0.105.3 release already included Open Ephys fix **#4883**, which avoids `set_times` for timestamp loading and uses a memory map; 0.106.0 also lists that fix. It is a specific reader correction, not proof that arbitrary recording layouts satisfy this project's contract. [D6, D13–D14]

Feature-test the locked reader once in the adapter contract suite. Keep inference independent of SpikeInterface classes: translate its segment/channel/time metadata into v2, then build a separate integer-time comparison view. Never round the only copy of continuous times. Preserve lockfile, extractor version, source format version, and reader options in every real-data run.

Official sorter wrappers include `dartsort`, `kilosort4`, `mountainsort5`, and others; internal sorters include `spykingcircus2` and `tridesclous2`. External sorters need their own installation or pinned container, and internal sorters may need extras. A listed wrapper establishes an integration route only. It does **not** establish bundled dependencies, a compatible combined environment, support for this tetrode/ring configuration, deterministic execution, or measured performance. Each baseline gets its own lock/container digest, parameters, resource profile, and smoke-test result. [D15]

### NeuroConv boundary

Official conversion examples provide `NeuralynxRecordingInterface` and `OpenEphysRecordingInterface`; the latter dispatches among supported Open Ephys formats. Both expose metadata extraction and conversion workflows. [D7–D8] Use these supported readers/converters when they meet the recorded timing contract. NeuroConv is an integration dependency, not the numerical inference engine. The adapter must verify small converted intervals against the canonical read before relying on a conversion for a full session.

## 5. Canonical result contract

The result is a directory with a manifest and independently versioned tables. P0-02 defines the production-v2 time and amplitude fields together; P2-02 adds physiology inference without changing their meaning. Large scientific arrays can move to chunked storage after P4; the schema must not depend on a particular container.

| Product | Required content |
|---|---|
| `run.json` | Schema v2; `amplitude_convention: relative_to_unit_baseline`; input/config/code hashes; exact dependency/hardware versions; precision and deterministic mode; enabled capabilities; warnings and completion state. |
| `units` | Stable run-local unit IDs; template version; optional `anchor_group_id`; `support_channel_ids`; derived acquisition `group_ids`; versioned inference-neighborhood ID; status; quality diagnostics; identity lineage; positive `baseline_amplitude_uv`; `amplitude_gauge_id`; `reference_grid_id`; baseline/calibration status and eligibility metadata. |
| `events` | Stable event ID; continuous time; segment-local `sample_index` and `fractional_offset`; best unit/template version or unresolved/null; positive dimensionless `amplitude_rel` for an active assigned event; detection score; edge/mask status. |
| `alternatives` | Event or connected overlap component; competing assignments; null model; score type; normalization domain; calibration version if present. |
| `templates` | Dimensionless shape representation and basis plus the linked unit baseline, or an explicitly derived voltage-valued cache; fixed reference-grid normalization; support; channel map; uncertainty if actually estimated. |
| `states` | Knot times; group/relative displacement parameters; gauge; observability and prior-sensitivity diagnostics. |
| `intervals` | Recording observation intervals; exclusions; gaps; behavioral epochs; unit observation intervals. |
| `fit_trace` | Objective components; accepted/rejected updates; stopping reason; residual checks and resource usage. |
| `curation_history` | Original automated result ID; event mapping; each merge/split/label operation and resulting lineage. |

### Production amplitude fields and migration boundary

The production event/unit join must resolve a positive finite `amplitude_rel` and `baseline_amplitude_uv` in one named gauge. Use `amplitude_gauge_id: unit_l2_reference_grid_median_log_v1`: the baseline shape has discrete unit L2 norm on `reference_grid_id`, in the unwhitened measured-voltage domain, and sufficiently supported eligible calibration events have median log relative amplitude zero. Preserve the reference grid, channel support, waveform/template version, calibration interval/selection rule and fallback status with the unit. This baseline is the coefficient scale under that grid norm, not automatically peak or peak-to-peak µV.

An active event renders `amplitude_rel * baseline_amplitude_uv * normalized_shape`. A renderer receiving an already voltage-valued field renders only `amplitude_rel * field`. The equivalent forms must not be composed into a second baseline multiplication. Unresolved/null records have null amplitude and explicit status; active alternatives each carry a positive amplitude under the corresponding candidate unit/version.

Production validation rejects a missing baseline, unknown gauge, wrong or nonfinite units, nonpositive active amplitude, mismatched unit/template version, and a production `amplitude_uv` column. A legacy artifact carrying `schema_version=2` and `migration_scope=reference_v1_fixture_only` still fails this contract; its schema number documents coordinate migration only. `amplitude_uv` remains confined to legacy reference payloads and their migration provenance, not accepted as an alias for `amplitude_rel`.

Full migration additionally loads and verifies the matching template bank and calibration provenance. For a fixed waveform representation, divide the legacy coefficient by the chosen positive baseline and multiply its dimensionless template by the same baseline when constructing the voltage-valued field. Preserve every rendered voltage and physical time, and transform prior/bound semantics explicitly. The linear-to-C2 waveform representation conversion is a separate approximation with its own voltage/timing error checks. An exact index/amplitude mapping does not establish exact equality between two interpolation families at arbitrary fractional offsets.

Zero legacy coefficients require either explicit inactive-event exclusion with original row/ID and reason retained, or a clear failure if no such policy was requested. Do not silently drop them, replace zero with epsilon, or pass them into a log prior. The original source artifact is immutable. P0-02 is incomplete if only the existing coordinate helper is wrapped and renamed.

A geometric state must specify whether it is measured, prior-constrained, inferred relative motion, or a latent deformation coordinate. Do not export arbitrary fitted coordinates as measured electrode locations. Diagnostic scores and calibrated probabilities use different column names. A probability has a defined hypothesis space and a documented calibration source; absent those, use `score` and leave probability fields null.

Acquisition membership is immutable metadata of each channel. A unit's optional `anchor_group_id` records its home/proposal origin; it is not an exclusive footprint constraint. `support_channel_ids` lists the physical channels in that unit's declared model support, and its `group_ids` is the derived set of acquisition groups represented there. A cross-group shared-source hypothesis may therefore have several `group_ids` while retaining the original channel memberships and mechanical graph. An inference neighborhood can contain multiple separate units without merging their identities; its versioned ID must not replace either their support or their lineage.

An overlap component may contain multiple spikes from different neurons at nearly the same time. Its alternatives are combinations of assignments and counts, not a single exclusive class per timestamp. Use a component table plus its proposed events to preserve this structure.

## 6. Early local NWB input, remote access, and NWB export

### Local `ElectricalSeries` input: P1-03

Select the exact series by its full object path, then resolve its `electrodes` region into rows of the NWB electrode table. That region determines channel order; table row positions and stored electrode IDs are different concepts. PyNWB reads datasets lazily and supports slicing while the file remains open. [D10, D16] The adapter must require a series selection when several plausible raw/AP/LFP series exist, preserve the declared signal role/filtering, and read only requested frames/channels. Inspect shape/dtype/chunk metadata without converting the complete dataset or timestamp vector to a NumPy array.

For `ElectricalSeries`, the schema fixes physical units to volts and applies the optional channel multiplier before the scalar offset. [D9] The canonical conversion is

\[
y_{ic}^{\mathrm{uV}}=10^6\left(x_{ic}\,\mathrm{conversion}\,\mathrm{channel\_conversion}_c+\mathrm{offset}\right),
\]

with channel conversion defaulting to one and offset to zero when absent. Check every multiplier against the selected channel ordering. Do not apply a reader's already-scaled output a second time. NWB's standard offset is scalar; distinct channel offsets require explicit source metadata and an audited derived representation, never an assumed per-channel field.

Use the series' explicit `timestamps`, or `starting_time + i/rate` when it uses regular timing. NWB timestamps refer to `timestamps_reference_time`, which need not equal `session_start_time`. [D9] Keep the original time reference, units, and mapping. Irregular timestamps do not become uniformly sampled merely because a median rate can be estimated. A fitting kernel that requires a regular grid must reject that interval or use a separately declared resampling transform; gaps remain missing. Resolve any external links through an explicit source allow-list and manifest rather than discovering or downloading targets implicitly.

The first acceptance fixture combines permuted/noncontiguous electrode IDs, a subset region, non-unit global and channel conversions, a nonzero offset, and a nonzero time origin. A second fixture uses explicit timestamps with a gap. Compare a bounded local read against independently computed values, and exercise close/reopen and detached-buffer behavior. These are P1-03 reader gates, not P4 export gates.

### Versioned DANDI/S3 range streaming: optional adapter

Official DANDI/PyNWB examples resolve an asset through the DANDI API and stream NWB with range-capable file access and local caching. NWB-Zarr uses a separately compatible store/backend. [D17–D18] This project's remote contract is stricter than a tutorial's mutable `draft` example:

1. Require an explicitly selected Dandiset **published version**, asset ID/path, data license/access permission, expected byte length, digest type/value, series path, channel selection, and requested clip interval. A draft can be used only as a recorded development snapshot with a content identifier; it cannot masquerade as an immutable release.
2. Resolve a read-only content URL using authorized credentials. Retain the stable asset locator; redact tokens and signed query strings from logs. Expiring URLs are transport details, not dataset identity. Record public/private access mode without recording secrets.
3. Use bounded byte-range/chunk reads with timeouts, retry limits, and explicit RAM/disk/network budgets. Check range responses and source identity. If the server ignores ranges or a backend would download the whole object, stop with an actionable message; do not silently fall back to a multi-gigabyte download.
4. Key cache entries by dataset version, immutable asset identity/digest, backend schema and chunk/range identity. Verify downloaded blocks where a trusted block digest exists. A DANDI multipart digest, S3 ETag, sampled-block hash, and full SHA-256 are different algorithms/scopes; preserve their labels. A partial read cannot prove a whole-object SHA-256.
5. Cache only the bytes authorized for this access context; bound eviction and concurrent writes, publish entries atomically, and reject stale/changed objects. Count fetched bytes and cache hits in the report. Returning a ten-second clip must not allocate the session or eagerly read its entire timestamp vector.
6. Keep remote handles/cache state outside the numerical core. Return owned bounded read buffers, close nested PyNWB/HDF5/transport handles in order, and reopen handles per worker instead of sharing a mutable HDF5 handle across processes. Test interrupted reads, stale credentials, cache reuse, source change, and a server without range support.

Remote access is opt-in. Remote integration tests apply when that adapter is enabled; offline mocked range/cache/failure tests can qualify its contract without a network dataset. An unavailable or disabled remote adapter is recorded as such and does not block the NCS/local-NWB Gate A work. Importing the package, generating a fixture, inspecting an asset manifest, or running the reference tests never initiates a recording download. Permissions, integrity and resource checks are required implementation behavior, not a claim that the current package has a streaming reader.

### NWB export: P4

NWB `Units.spike_times` provides the selected point-estimate train in seconds relative to the file's timestamp reference. PyNWB documents electrode tables, raw/LFP `ElectricalSeries`, and the `Units` workflow. [D9–D10]

The first exporter writes sorted units, their valid observation intervals, source references, and a documented processing module containing event/alternative tables. Use supported `DynamicTable` objects for custom data and a schema version attribute/column; do not invent nonstandard fields on `Units` and assume other tools will understand them. Standard `Units.spike_times` contains the selected point estimate. The processing tables retain event IDs, timing offsets, unresolved events, competing hypotheses, and original automated assignments. Define an NWB extension later only if interoperability warrants it.

For a float microvolt signal being stored directly, multiply by `1e-6` and set conversion consistently. For integer storage, encode the correct volts/count conversion exactly once. The exporter must round-trip a nontrivial channel-specific scale, a nonzero offset, and a clock discontinuity; if a chosen NWB pathway cannot express channel-specific offsets directly, preconvert that derived data or split the series and document the choice. Never silently average offsets.

Export separate series for distinct continuous intervals or use explicit timestamps when that is the supported faithful representation. Gaps remain intervals without observations. Raw source files may stay outside the sorting NWB: put their locations and hashes in a source-manifest table, or use supported links to an existing NWB acquisition file. An arbitrary path string is not a functional NWB external-data link.

P4 acceptance: validate with the pinned PyNWB/schema tools; reopen; recover event times and unit IDs; compare conversion on sampled channels/frames; verify exclusions and source manifest; and round-trip all custom tables. Schema validation alone does not establish scientific correctness.

## 7. Phy and Sorrel curation

Phy expects integer sample indices, common ordering across per-spike arrays, channel mapping, and a configuration file. Its editable assignments are in `spike_clusters.npy`; original template assignments remain separate. [D11–D12]

Therefore export a deterministic view with an `event_id` sidecar and a full precision time sidecar. Round only the compatibility index. Define collisions caused by rounding and allow two distinct events at the same integer sample. To start, export one continuous segment per curation directory. Supporting concatenated segments requires an explicit reversible offset map and protected gap spans; do not pretend gaps are real samples. Reimport merges/splits as lineage and assignment edits, keeping the automated fit and raw evidence intact. Recompute affected diagnostics rather than carrying stale unit metrics forward.

Sorrel is a concrete curation target. Its official `sorrel-io` crate documents a memory-mapped Phy/Kilosort backend, a native binary-folder `SortingAnalyzer` backend, and a SpikeInterface `curation.json` reader. The project documentation entry point is `https://sorrel.beloda.co/docs`; resolve and pin its release/commit when implementing the adapter. [D19–D20]

The official `sorrel-data` 0.5.1 writer documents these interchange limits: a sealed Phy save stores assignments in `spike_clusters.npy` and uses labels-only JSON; structural histories use SpikeInterface's `SequentialCuration` list. A split indexes the **current time-sorted unit train**, and split/merge unit IDs can be remapped. Notes have no JSON slot. `AddSpikes` rescue operations are marked `sorrel_unrepresentable`, and `sorrel.read_curation` raises for them. [D21] These facts do not establish that every Sorrel import path replays every operation, or that JSON carries this project's event alternatives, fractional times, and provenance.

Begin with the deterministic Phy view plus the canonical event-ID/time sidecars. Preserve all original event IDs through merges/splits; validate row order and source-unit versions before replaying split indices. Never infer event identity from rounded time alone. Require a release-specific round trip for labels, merge, split, merge-then-split, repeated split, and same-integer-time events. Unsupported edits must return an explicit capability error or a documented loss record, never silently disappear. The canonical result and local curation history remain authoritative; unrepresentable new events need a separate validated event import.

## 8. Required integration fixtures

| Fixture | Failure it must catch |
|---|---|
| Two gains plus nonzero offset | Double calibration, wrong µV/V conversion, wrong channel order. |
| Open Ephys old/new timestamp layout | Filename-based time-unit guessing. |
| Separate recordings in one experiment; separate experiments | False clock resets and false clock continuity. |
| NCS final partial record and a missing record | Counting padding as data; hiding a gap. |
| NCS unequal channel coverage | Accidental synchronized observations where a channel is absent. |
| Offset event near a segment end | Rounding into another segment; incomplete support treated as full. |
| NWB float and integer-scaled voltage | Unit loss and repeated scale application. |
| NWB electrode region, channel conversion, scalar offset, timestamp reference | Treating electrode table row order as channel order, offset scaling errors, and shifted event times. |
| Local ten-second slice; remote equivalent when enabled, with byte and memory counters | Eager full-session loading or an implicit large download. |
| Optional remote adapter: changed digest, expired URL, interrupted range, stale cache; offline mocks permitted | Mixing bytes from different assets, credential leakage, and incomplete reads reported as observations. |
| Explicit schema-v1 to v2 import across two segments with a gap | Silent reinterpretation of storage-global indices as segment-local indices. |
| Legacy coefficient 30 µV, baseline 20 µV, same normalized shape | Copying 30 into `amplitude_rel` instead of 1.5, or multiplying a voltage-valued field by the baseline twice. |
| Zero/negative/nonfinite amplitude, absent baseline, mixed-gauge unit versions | Invalid active-event domain, fabricated epsilon events, or promoting a coordinate-only migration to production v2. |
| Baseline/grid rescaling with event amplitudes, prior bounds and covariance | Changed rendered voltage, stale priors or amplitude uncertainty in an undeclared coordinate. |
| Two events rounding to one sample | Event loss in SpikeInterface/Phy export. |
| Curation merge then split | Reusing stale IDs or dropping uncertainty provenance. |

## Sources

Retrieved 2026-12-12. These establish external format/API facts; the contracts and acceptance rules above are project design decisions.

- **D1:** [Open Ephys Binary format](https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Binary-format.html).
- **D2:** [Open Ephys 0.6 changes](https://open-ephys.github.io/gui-docs/User-Manual/Whats-new-in-v06x.html).
- **D3:** [Open Ephys synchronization](https://open-ephys.github.io/gui-docs/Tutorials/Data-Synchronization.html).
- **D4:** [Neuralynx Data File Formats, revision 1.1, 2013](https://neuralynx.com/_software/NeuralynxDataFileFormats.pdf).
- **D5:** [Neuralynx vendor data-format and calibration notes](https://neuralynx.fh-co.com/article/neuralynx-data-file-formats/).
- **D6:** [SpikeInterface core documentation](https://spikeinterface.readthedocs.io/en/latest/modules/core.html), checked against the selected 0.106.0 release; lock the installed API before adapter validation.
- **D7:** [NeuroConv Neuralynx conversion example](https://neuroconv.readthedocs.io/en/stable/conversion_examples_gallery/recording/neuralynx.html).
- **D8:** [NeuroConv Open Ephys conversion example](https://neuroconv.readthedocs.io/en/stable/conversion_examples_gallery/recording/openephys.html).
- **D9:** [NWB schema: TimeSeries, ElectricalSeries, Units](https://nwb-schema.readthedocs.io/en/latest/format.html).
- **D10:** [PyNWB extracellular electrophysiology tutorial](https://pynwb.readthedocs.io/en/stable/tutorials/domain/ecephys.html).
- **D11:** [Phy dataset contract](https://phy.readthedocs.io/en/latest/dataset/).
- **D12:** [Phy saved outputs](https://phy.readthedocs.io/en/latest/outputs/).
- **D13:** [SpikeInterface 0.106.0 release notes](https://spikeinterface.readthedocs.io/en/latest/releases/0.106.0.html) and [version-specific PyPI record](https://pypi.org/project/spikeinterface/0.106.0/), released 2026-11-13.
- **D14:** [SpikeInterface 0.105.3 release notes](https://spikeinterface.readthedocs.io/en/0.105.4/releases/0.105.3.html), released 2026-10-20; Open Ephys fix #4883.
- **D15:** [SpikeInterface sorter wrappers and installation requirements](https://spikeinterface.readthedocs.io/en/latest/modules/sorters.html).
- **D16:** [PyNWB reading and exploring an NWB file](https://pynwb.readthedocs.io/en/stable/tutorials/general/plot_read_basics.html).
- **D17:** [DANDI streaming tutorial](https://docs.dandiarchive.org/example-notebooks/tutorials/bcm_2024/analysis-demo/).
- **D18:** [PyNWB streaming tutorial](https://pynwb.readthedocs.io/en/stable/tutorials/advanced_io/streaming.html) and [HDMF-Zarr S3 streaming](https://hdmf-zarr.readthedocs.io/en/stable/tutorials/plot_s3_streaming.html).
- **D19:** [Sorrel documentation entry point](https://sorrel.beloda.co/docs). Direct retrieval was unavailable on 2026-12-12; the crate sources below substantiate the stated interchange capabilities.
- **D20:** [Official `sorrel-io` crate documentation](https://docs.rs/sorrel-io/latest/sorrel_io/). The retrieved latest/index snapshots differ in version; lock a release before relying on a specific reader operation.
- **D21:** [Official `sorrel-data` 0.5.1 curation JSON writer documentation](https://docs.rs/sorrel-data/latest/sorrel_data/curation_json/index.html).
