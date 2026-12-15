"""Strict native NPZ fixture I/O. Hardware adapters are deliberately absent."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .core import Event, Recording, Segment, event_stencil, owning_segment, validate_templates


def _require_array(value: np.ndarray, name: str, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    """The v1 native fixture schema is exact; unsupported representations fail."""
    if value.dtype != np.dtype(dtype) or value.shape != shape:
        raise ValueError(f"{name} must have dtype {np.dtype(dtype)} and shape {shape}")
    return value


def _require_schema(data: np.lib.npyio.NpzFile) -> None:
    version = _require_array(data["schema_version"], "schema_version", np.int64, ())
    if version.item() != 1:
        raise ValueError("Unsupported fixture schema version")


def _require_text(data: np.lib.npyio.NpzFile, name: str, expected: str) -> None:
    value = data[name]
    if value.shape != () or value.dtype.kind != "U" or value.item() != expected:
        raise ValueError(f"{name} must be the scalar string {expected!r}")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def save_recording(path: str | Path, recording: Recording) -> None:
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, schema_version=np.int64(1), voltage_unit="uV",
                            voltage_uv=recording.voltage_uv, valid_mask=recording.valid_mask,
                            noise_std_uv=recording.noise_std_uv, sampling_rate_hz=np.float64(recording.sampling_rate_hz),
                            segment_start=np.array([s.start for s in recording.segments], dtype=np.int64),
                            segment_stop=np.array([s.stop for s in recording.segments], dtype=np.int64),
                            segment_start_time_seconds=np.array([s.start_time_seconds for s in recording.segments], dtype=np.float64),
                            channel_ids=np.arange(recording.voltage_uv.shape[1], dtype=np.int64))


def load_recording(path: str | Path) -> Recording:
    with np.load(path, allow_pickle=False) as data:
        _require_schema(data)
        _require_text(data, "voltage_unit", "uV")
        voltage = data["voltage_uv"]
        if voltage.ndim != 2 or min(voltage.shape) < 1:
            raise ValueError("Voltage must be nonempty [samples,channels]")
        _require_array(voltage, "voltage_uv", np.float64, voltage.shape)
        _require_array(data["valid_mask"], "valid_mask", np.bool_, voltage.shape)
        _require_array(data["noise_std_uv"], "noise_std_uv", np.float64, (voltage.shape[1],))
        _require_array(data["sampling_rate_hz"], "sampling_rate_hz", np.float64, ())
        channel_ids = _require_array(data["channel_ids"], "channel_ids", np.int64, (voltage.shape[1],))
        if not np.array_equal(channel_ids, np.arange(voltage.shape[1], dtype=np.int64)):
            raise ValueError("The v1 fixture supports only ordinal channel IDs 0..C-1; explicit mappings require an adapter")
        starts, stops, times = data["segment_start"], data["segment_stop"], data["segment_start_time_seconds"]
        if starts.ndim != 1:
            raise ValueError("Segment arrays must be one-dimensional")
        _require_array(starts, "segment_start", np.int64, starts.shape)
        _require_array(stops, "segment_stop", np.int64, starts.shape)
        _require_array(times, "segment_start_time_seconds", np.float64, starts.shape)
        segments = tuple(Segment(int(a), int(b), float(c)) for a, b, c in zip(starts, stops, times))
        return Recording(voltage, data["valid_mask"], data["noise_std_uv"], float(data["sampling_rate_hz"]), segments)


def save_templates(path: str | Path, templates: np.ndarray) -> None:
    t = validate_templates(templates)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, schema_version=np.int64(1), templates=t,
                            axes="units,support_samples,channels", amplitude_gauge="unit_l2_norm")


def load_templates(path: str | Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        _require_schema(data)
        _require_text(data, "axes", "units,support_samples,channels")
        _require_text(data, "amplitude_gauge", "unit_l2_norm")
        templates = data["templates"]
        _require_array(templates, "templates", np.float64, templates.shape)
        return validate_templates(templates).copy()


def save_events(path: str | Path, events: tuple[Event, ...], recording: Recording,
                templates: np.ndarray, delta_nll: tuple[float, ...] | None = None) -> None:
    if delta_nll is not None and len(delta_nll) != len(events):
        raise ValueError("Evidence length mismatch")
    if delta_nll is not None and (not np.all(np.isfinite(delta_nll)) or np.any(np.asarray(delta_nll) < 0)):
        raise ValueError("Conditional evidence must be nonnegative and finite")
    segment_ids = []
    for event in events:
        start, stop, _ = event_stencil(templates[event.unit_id], event)
        segment_ids.append(owning_segment(start, stop, recording.segments))
    fields = {
        "schema_version": np.int64(1),
        "unit_id": np.array([e.unit_id for e in events], dtype=np.int64),
        "sample_index": np.array([e.sample_index for e in events], dtype=np.int64),
        "fractional_offset": np.array([e.fractional_offset for e in events], dtype=np.float64),
        "amplitude_uv": np.array([e.amplitude_uv for e in events], dtype=np.float64),
        "time_seconds": np.array([recording.time_seconds(e.position) for e in events], dtype=np.float64),
        "segment_id": np.array(segment_ids, dtype=np.int64),
        "confidence_status": "uncalibrated",
    }
    if delta_nll is not None:
        fields["conditional_leave_one_out_delta_nll"] = np.asarray(delta_nll, dtype=np.float64)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **fields)


def load_events(path: str | Path) -> tuple[Event, ...]:
    """Validate the v1 table structurally.

    Checking stored acquisition times against sample positions additionally needs
    the source recording clock; this standalone reader does not claim that check.
    """
    with np.load(path, allow_pickle=False) as data:
        _require_schema(data)
        _require_text(data, "confidence_status", "uncalibrated")
        unit, index, offset, amplitude = (data[key] for key in ("unit_id", "sample_index", "fractional_offset", "amplitude_uv"))
        if unit.ndim != 1:
            raise ValueError("Event columns must be one-dimensional")
        for name in ("unit_id", "sample_index", "segment_id"):
            value = _require_array(data[name], name, np.int64, unit.shape)
            if np.any(value < 0):
                raise ValueError(f"{name} must be nonnegative")
        for name in ("fractional_offset", "amplitude_uv", "time_seconds"):
            value = _require_array(data[name], name, np.float64, unit.shape)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
        if "conditional_leave_one_out_delta_nll" in data:
            evidence = _require_array(data["conditional_leave_one_out_delta_nll"],
                                      "conditional_leave_one_out_delta_nll", np.float64, unit.shape)
            if not np.all(np.isfinite(evidence)) or np.any(evidence < 0):
                raise ValueError("Conditional evidence must be nonnegative and finite")
        return tuple(Event(int(u), int(i), float(d), float(a)) for u, i, d, a in zip(unit, index, offset, amplitude))
