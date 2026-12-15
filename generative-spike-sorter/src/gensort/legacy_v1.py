"""Explicit migration of reference schema-v1 event fixtures, outside fitting.

V1 sample_index is a row of concatenated storage. The v2 migration result uses
segment-local sample_index and carries its source clock map. Fractional offsets,
stored acquisition seconds and every extra evidence field are retained. The
unit-L2 reference template gauge and amplitude_uv are also retained: this is not
the separate calibration to a voltage-valued field and relative amplitude.
That gauge follows the v1 contract; no template bank is supplied for verification.

The coordinate-only API stays separate from promote(), which additionally
verifies a frozen template artifact and an explicit calibration record.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Mapping

import numpy as np
from numpy.typing import NDArray

from . import contracts as v2
from .core import Event, Recording, Segment, event_stencil, owning_segment, validate_segments
from .io import load_events, load_templates


CLOCK_ATOL_SECONDS = 1e-12
_INT_COLUMNS = ("unit_id", "sample_index", "segment_id")
_FLOAT_COLUMNS = ("fractional_offset", "amplitude_uv", "time_seconds")
_COLUMNS = _INT_COLUMNS + _FLOAT_COLUMNS
_MIGRATION_FIELDS = frozenset({
    "schema_version", "sample_index_scope", "source_schema_version",
    "source_sample_index_scope", "migration_scope", "source_events_sha256",
    "source_sampling_rate_hz", "source_segment_start", "source_segment_stop",
    "source_segment_start_time_seconds",
})


def _readonly(value: np.ndarray) -> np.ndarray:
    array = np.array(value, copy=True)
    if array.dtype.hasobject:
        raise ValueError("Object/pickled metadata is not supported")
    # Bytes-backed arrays cannot be made writable again with setflags().
    if array.dtype.itemsize:
        return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    array.flags.writeable = False
    return array


def _text(value: np.ndarray, name: str, expected: str) -> None:
    if value.shape != () or value.dtype.kind != "U" or value.item() != expected:
        raise ValueError(f"{name} must be the scalar string {expected!r}")


@dataclass(frozen=True, slots=True, eq=False)
class SegmentLocalEventsV2:
    """Frozen migration table; arrays and the extra-field mapping are read-only.

    Source segments describe v1 concatenated storage, not inserted gap samples.
    Only event-center ownership is checked. Times must agree with the source
    clock to 1e-12 seconds absolute tolerance (no relative timestamp tolerance).
    """

    unit_id: NDArray[np.int64]
    sample_index: NDArray[np.int64]
    segment_id: NDArray[np.int64]
    fractional_offset: NDArray[np.float64]
    amplitude_uv: NDArray[np.float64]
    time_seconds: NDArray[np.float64]
    source_segments: tuple[Segment, ...]
    source_sampling_rate_hz: float
    source_events_sha256: str
    extra_fields: Mapping[str, np.ndarray]

    schema_version: ClassVar[int] = 2
    sample_index_scope: ClassVar[str] = "segment_local"
    amplitude_gauge: ClassVar[str] = "unit_l2_norm"
    amplitude_unit: ClassVar[str] = "uV"

    def __post_init__(self) -> None:
        segments = tuple(self.source_segments)
        if not segments or not all(isinstance(item, Segment) for item in segments):
            raise ValueError("A validated source segment map is required")
        validate_segments(segments, segments[-1].stop, self.source_sampling_rate_hz)
        if (not isinstance(self.source_events_sha256, str) or len(self.source_events_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.source_events_sha256)):
            raise ValueError("source_events_sha256 must identify the original event bytes")
        shape = np.asarray(self.unit_id).shape
        if len(shape) != 1:
            raise ValueError("Event columns must be one-dimensional")
        for name in _COLUMNS:
            value = np.asarray(getattr(self, name))
            dtype = np.int64 if name in _INT_COLUMNS else np.float64
            if value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError(f"{name} must have dtype {np.dtype(dtype)} and shape {shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, _readonly(value))
        if np.any(self.unit_id < 0) or np.any(self.amplitude_uv < 0):
            raise ValueError("Unit IDs and amplitudes must be nonnegative")
        if np.any(self.fractional_offset < -0.5) or np.any(self.fractional_offset >= 0.5):
            raise ValueError("fractional_offset must be in [-0.5, 0.5)")
        for row, (segment_id, index, offset, seconds) in enumerate(zip(
                self.segment_id, self.sample_index, self.fractional_offset, self.time_seconds)):
            if not 0 <= segment_id < len(segments):
                raise ValueError(f"row {row}: segment_id is outside the source segment map")
            segment = segments[int(segment_id)]
            length = segment.stop - segment.start
            position = int(index) + float(offset)
            if not 0 <= index < length or not 0 <= position < length:
                raise ValueError(f"row {row}: integer center and fractional position must belong to segment {segment_id}")
            expected = segment.start_time_seconds + position / self.source_sampling_rate_hz
            if not np.isfinite(expected) or abs(float(seconds) - expected) > CLOCK_ATOL_SECONDS:
                raise ValueError(f"row {row}: time_seconds disagrees with source clock (stored {seconds!r}, expected {expected!r})")
        extras = {}
        for name, value in self.extra_fields.items():
            if not isinstance(name, str) or name in _COLUMNS or name in _MIGRATION_FIELDS:
                raise ValueError(f"Extra field {name!r} collides with migration coordinates/metadata")
            extras[name] = _readonly(value)
        if "confidence_status" not in extras:
            raise ValueError("Reference confidence_status must be preserved")
        _text(extras["confidence_status"], "confidence_status", "uncalibrated")
        for name, expected in (("amplitude_gauge", self.amplitude_gauge), ("amplitude_unit", self.amplitude_unit)):
            if name in extras:
                _text(extras[name], name, expected)
        evidence = extras.get("conditional_leave_one_out_delta_nll")
        if evidence is not None and (evidence.dtype != np.dtype(np.float64) or evidence.shape != shape
                                     or not np.all(np.isfinite(evidence)) or np.any(evidence < 0)):
            raise ValueError("Conditional evidence must remain a finite nonnegative float64 event column")
        object.__setattr__(self, "source_segments", segments)
        object.__setattr__(self, "source_sampling_rate_hz", float(self.source_sampling_rate_hz))
        object.__setattr__(self, "extra_fields", MappingProxyType(extras))

    def __len__(self) -> int:
        return len(self.unit_id)

    def to_legacy_events(self) -> tuple[Event, ...]:
        """Reverse the coordinate mapping in memory, using the retained clock map."""
        return tuple(Event(int(unit), self.source_segments[int(segment)].start + int(index),
                           float(offset), float(amplitude))
                     for unit, segment, index, offset, amplitude in zip(
                         self.unit_id, self.segment_id, self.sample_index,
                         self.fractional_offset, self.amplitude_uv))

    def as_npz_fields(self) -> dict[str, np.ndarray]:
        """Return the explicitly versioned migration payload, including evidence."""
        fields = {name: getattr(self, name) for name in _COLUMNS}
        fields.update(self.extra_fields)
        fields.setdefault("amplitude_gauge", np.array(self.amplitude_gauge))
        fields.setdefault("amplitude_unit", np.array(self.amplitude_unit))
        fields.update({
            "schema_version": np.array(2, dtype=np.int64),
            "sample_index_scope": np.array("segment_local"),
            "source_schema_version": np.array(1, dtype=np.int64),
            "source_sample_index_scope": np.array("storage_global"),
            "migration_scope": np.array("reference_v1_fixture_only"),
            "source_events_sha256": np.array(self.source_events_sha256),
            "source_sampling_rate_hz": np.array(self.source_sampling_rate_hz, dtype=np.float64),
            "source_segment_start": np.array([s.start for s in self.source_segments], dtype=np.int64),
            "source_segment_stop": np.array([s.stop for s in self.source_segments], dtype=np.int64),
            "source_segment_start_time_seconds": np.array([s.start_time_seconds for s in self.source_segments], dtype=np.float64),
        })
        return fields


def load_events_v1(path: str | Path, recording: Recording) -> SegmentLocalEventsV2:
    """Validate one immutable v1 byte snapshot, then convert its sample indices.

    The existing load_events validates the original v1 table. Reading that same
    byte snapshot again preserves fields which its Event-only return discards.
    No schema/index scope is guessed, and unknown metadata is never unpickled.
    """
    if not isinstance(recording, Recording):
        raise TypeError("Migration requires a validated gensort.core.Recording")
    validate_segments(recording.segments, len(recording.voltage_uv), recording.sampling_rate_hz)
    snapshot = Path(path).read_bytes()
    # io.load_events delegates to np.load, which accepts seekable binary streams;
    # its legacy annotation is narrower. A snapshot avoids two path-read races.
    try:
        events = load_events(BytesIO(snapshot))  # type: ignore[arg-type]
        with np.load(BytesIO(snapshot), allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("Duplicate NPZ field names are ambiguous")
            fields = {name: archive[name] for name in archive.files}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid reference schema-v1 events: {exc}") from exc
    if "sample_index_scope" in fields:
        _text(fields.pop("sample_index_scope"), "sample_index_scope", "storage_global")
    local_indices = []
    for row, (event, segment_id) in enumerate(zip(events, fields["segment_id"])):
        if not 0 <= segment_id < len(recording.segments):
            raise ValueError(f"row {row}: segment_id is outside the source recording")
        segment = recording.segments[int(segment_id)]
        if not segment.start <= event.sample_index < segment.stop:
            raise ValueError(f"row {row}: storage-global sample_index does not belong to declared segment {segment_id}")
        local_indices.append(event.sample_index - segment.start)
    columns = {name: fields[name] for name in _COLUMNS}
    columns["sample_index"] = np.array(local_indices, dtype=np.int64)
    extras = {name: value for name, value in fields.items() if name not in _COLUMNS and name != "schema_version"}
    return SegmentLocalEventsV2(
        **columns, source_segments=recording.segments,
        source_sampling_rate_hz=recording.sampling_rate_hz,
        source_events_sha256=hashlib.sha256(snapshot).hexdigest(), extra_fields=extras,
    )


def write_events_v2(path: str | Path, table: SegmentLocalEventsV2) -> None:
    """Create a new migration NPZ. Existing files, including v1 originals, fail."""
    if not isinstance(table, SegmentLocalEventsV2):
        raise TypeError("Expected a validated SegmentLocalEventsV2 migration table")
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **table.as_npz_fields())


def migrate_events_v1(source: str | Path, destination: str | Path,
                      recording: Recording) -> SegmentLocalEventsV2:
    """Validate, migrate, and write a separate v2 reference event artifact."""
    table = load_events_v1(source, recording)
    write_events_v2(destination, table)
    return table


def promote(events: Path, templates: Path, recording: Recording, *, template_sha256: str,
            baselines_uv: tuple[float, ...], channel_groups: dict[str, str], calibration_id: str):
    """Reparameterize a declared linear bank. No interpolation or prior conversion."""
    table = load_events_v1(events, recording)
    snapshot = templates.read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != template_sha256:
        raise ValueError("template artifact disagrees with source manifest")
    bank = load_templates(BytesIO(snapshot))
    channels = tuple(channel_groups)
    if (len(bank) != len(baselines_uv) or bank.shape[2] != len(channels)
            or len(channels) != recording.voltage_uv.shape[1] or np.any(table.unit_id >= len(bank))):
        raise ValueError("source unit/channel mapping mismatch")
    clocks = tuple(v2.Clock(str(i), "v1", s.stop-s.start, s.start_time_seconds,
                            table.source_sampling_rate_hz) for i, s in enumerate(table.source_segments))
    grid = f"measured_uv:linear:{table.source_sampling_rate_hz}Hz:{bank.shape[1]}:centered"
    units = tuple(v2.Unit(unit_id=str(i), template_version=template_sha256,
                          baseline_amplitude_uv=b, reference_grid_id=grid,
                          baseline_status="declared_reference", calibration_record_id=calibration_id,
                          support_channel_ids=channels, group_ids=tuple(dict.fromkeys(channel_groups.values())))
                  for i, b in enumerate(baselines_uv))
    active, inactive = [], []
    for row, event in enumerate(table.to_legacy_events()):
        identity = f"{table.source_events_sha256}:{row}"
        if event.amplitude_uv == 0:
            inactive.append((identity, "inactive_zero_coefficient"))
            continue
        start, stop, _ = event_stencil(bank[event.unit_id], event)
        if owning_segment(start, stop, recording.segments) != table.segment_id[row]:
            raise ValueError("waveform crosses a segment")
        u = units[event.unit_id]
        active.append(v2.Event(event_id=identity, unit_id=u.unit_id, template_version=u.template_version,
                               segment_id=str(table.segment_id[row]), clock_id="v1",
                               sample_index=int(table.sample_index[row]), fractional_offset=event.fractional_offset,
                               time_seconds=float(table.time_seconds[row]), status="assigned",
                               amplitude_rel=event.amplitude_uv / u.baseline_amplitude_uv))
    result = v2.payload(units, active)
    v2.parse(result, clocks, channel_groups)
    return result, clocks, bank, inactive


__all__ = ["SegmentLocalEventsV2", "load_events_v1", "write_events_v2", "migrate_events_v1", "promote"]
