"""Deterministic known-template sparse fitting.

Voltage axes: [samples, channels], in microvolts (uV). Template axes:
[units, support_samples, channels]; each unit has dimensionless unit L2 norm.
Event amplitude is consequently in uV and is NOT its peak channel voltage.
Event center = sample_index + fractional_offset, with offset in [-0.5, 0.5).
Segments partition concatenated sample storage, but preserve independent physical
start times. A stencil may never cross a segment boundary. Linear interpolation
is a reference fractional-delay approximation, not an analog reconstruction claim.

This module solves a restricted, nonconvex problem. Neither optimality, unknown
template recovery, electrode localization nor posterior calibration is claimed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import correlate


@dataclass(frozen=True, slots=True)
class Segment:
    start: int
    stop: int
    start_time_seconds: float


def validate_segments(segments: tuple[Segment, ...], n_samples: int, fs: float) -> None:
    if not segments or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Positive finite sampling rate and at least one segment required")
    previous_stop = 0
    previous_time_stop = -np.inf
    for segment in segments:
        if not isinstance(segment.start, (int, np.integer)) or not isinstance(segment.stop, (int, np.integer)):
            raise ValueError("Segment boundaries must be integer sample indices")
        if segment.start != previous_stop or segment.stop <= segment.start or segment.stop > n_samples:
            raise ValueError("Segments must partition all stored samples, without overlaps or holes")
        if not np.isfinite(segment.start_time_seconds) or segment.start_time_seconds < previous_time_stop - 1e-12:
            raise ValueError("Physical segment times must be finite and non-overlapping")
        previous_stop = segment.stop
        previous_time_stop = segment.start_time_seconds + (segment.stop - segment.start) / fs
    if previous_stop != n_samples:
        raise ValueError("Segments must cover all stored samples")


@dataclass(frozen=True)
class Recording:
    voltage_uv: np.ndarray
    valid_mask: np.ndarray
    noise_std_uv: np.ndarray
    sampling_rate_hz: float
    segments: tuple[Segment, ...]

    def __post_init__(self) -> None:
        y = np.array(self.voltage_uv, dtype=np.float64, copy=True)
        if np.asarray(self.valid_mask).dtype != np.bool_:
            raise ValueError("Observation mask must be Boolean; numeric masks are not implicitly converted")
        m = np.array(self.valid_mask, dtype=bool, copy=True)
        sigma = np.array(self.noise_std_uv, dtype=np.float64, copy=True)
        if y.ndim != 2 or min(y.shape) < 1:
            raise ValueError("Voltage must be nonempty [samples, channels]")
        if m.shape != y.shape or sigma.shape != (y.shape[1],):
            raise ValueError("Mask/noise shape mismatch")
        if not np.all(np.isfinite(y[m])) or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError("Observed voltage must be finite; noise scales must be positive finite")
        validate_segments(tuple(self.segments), len(y), self.sampling_rate_hz)
        for array in (y, m, sigma):
            array.flags.writeable = False
        object.__setattr__(self, "voltage_uv", y)
        object.__setattr__(self, "valid_mask", m)
        object.__setattr__(self, "noise_std_uv", sigma)
        object.__setattr__(self, "segments", tuple(self.segments))

    def time_seconds(self, sample_position: float) -> float:
        if not np.isfinite(sample_position):
            raise ValueError("Sample position must be finite")
        for segment in self.segments:
            if segment.start <= sample_position < segment.stop:
                return segment.start_time_seconds + (sample_position - segment.start) / self.sampling_rate_hz
        raise ValueError("Sample position outside recording")


@dataclass(frozen=True, slots=True)
class Event:
    unit_id: int
    sample_index: int
    fractional_offset: float
    amplitude_uv: float

    def __post_init__(self) -> None:
        if not isinstance(self.unit_id, (int, np.integer)) or self.unit_id < 0:
            raise ValueError("Unit ID must be a nonnegative integer")
        if not isinstance(self.sample_index, (int, np.integer)) or self.sample_index < 0:
            raise ValueError("Sample index must be a nonnegative integer")
        if not np.isfinite(self.fractional_offset) or not -0.5 <= self.fractional_offset < 0.5:
            raise ValueError("Fractional offset must be finite and in [-0.5, 0.5)")
        if not np.isfinite(self.amplitude_uv) or self.amplitude_uv < 0:
            raise ValueError("Amplitude must be nonnegative and finite")

    @property
    def position(self) -> float:
        return self.sample_index + self.fractional_offset


@dataclass(frozen=True, slots=True)
class SolverConfig:
    max_events: int = 64
    min_gain: float = 40.0
    refractory_ms: float = 0.6
    refinement_sweeps: int = 3
    min_valid_fraction: float = 0.85
    fractional_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        if not isinstance(self.max_events, int) or self.max_events < 1:
            raise ValueError("max_events must be a positive integer")
        if not isinstance(self.refinement_sweeps, int) or self.refinement_sweeps < 0:
            raise ValueError("refinement_sweeps must be a nonnegative integer")
        for name in ("min_gain", "refractory_ms", "fractional_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive finite")
        if not np.isfinite(self.min_valid_fraction) or not 0 < self.min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in (0, 1]")


@dataclass(frozen=True)
class FitResult:
    events: tuple[Event, ...]
    objective_history: tuple[float, ...]
    stopped_reason: str
    # Conditional leave-one-out Gaussian loss increases; these are NOT probabilities.
    event_delta_nll: tuple[float, ...]


def normalize_templates(templates: np.ndarray) -> np.ndarray:
    templates = np.asarray(templates, dtype=np.float64)
    if templates.ndim != 3 or templates.shape[0] < 1 or templates.shape[2] < 1:
        raise ValueError("Templates must have axes [units, support_samples, channels]")
    if templates.shape[1] < 3 or templates.shape[1] % 2 != 1 or not np.all(np.isfinite(templates)):
        raise ValueError("Template support must be finite, odd and at least 3 samples")
    norms = np.linalg.norm(templates, axis=(1, 2))
    if np.any(norms <= 0):
        raise ValueError("Every template must have nonzero norm")
    return templates / norms[:, None, None]


def validate_templates(templates: np.ndarray, n_channels: int | None = None) -> np.ndarray:
    t = np.asarray(templates, dtype=np.float64)
    normalized = normalize_templates(t)
    if n_channels is not None and t.shape[2] != n_channels:
        raise ValueError("Template channel count mismatch")
    if not np.allclose(t, normalized, rtol=1e-10, atol=1e-12):
        raise ValueError("Templates must be L2-normalized; call normalize_templates explicitly")
    return t


def event_stencil(template: np.ndarray, event: Event) -> tuple[int, int, np.ndarray]:
    """Return [start, stop) and unit-amplitude voltage [stencil samples, channels]."""
    half = template.shape[0] // 2
    offsets = np.arange(-half - 1, half + 2, dtype=np.float64)
    padded = np.pad(template, ((1, 1), (0, 0)))
    waveform = np.stack([
        np.interp(offsets - event.fractional_offset, offsets, padded[:, c], left=0.0, right=0.0)
        for c in range(template.shape[1])
    ], axis=1)
    return event.sample_index - half - 1, event.sample_index + half + 2, waveform


def owning_segment(start: int, stop: int, segments: tuple[Segment, ...]) -> int:
    for index, segment in enumerate(segments):
        if segment.start <= start and stop <= segment.stop:
            return index
    raise ValueError("Event stencil is outside a segment or crosses a recording gap")


def synthesize(templates: np.ndarray, events: Iterable[Event], n_samples: int,
               segments: tuple[Segment, ...]) -> np.ndarray:
    t = validate_templates(templates)
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be positive integer")
    output = np.zeros((n_samples, t.shape[2]), dtype=np.float64)
    for event in events:
        if event.unit_id >= len(t):
            raise ValueError("Unknown template ID")
        start, stop, waveform = event_stencil(t[event.unit_id], event)
        owning_segment(start, stop, segments)
        if start < 0 or stop > n_samples:
            raise ValueError("Event stencil outside output")
        output[start:stop] += event.amplitude_uv * waveform
    return output


def masked_gaussian_loss(recording: Recording, prediction_uv: np.ndarray) -> float:
    prediction = np.asarray(prediction_uv, dtype=np.float64)
    if prediction.shape != recording.voltage_uv.shape or not np.all(np.isfinite(prediction)):
        raise ValueError("Prediction must be finite and match voltage shape")
    # Multiplication by zero does not mask NaNs; select before arithmetic.
    residual = np.where(recording.valid_mask, recording.voltage_uv, 0.0) - np.where(recording.valid_mask, prediction, 0.0)
    return float(0.5 * np.sum((residual / recording.noise_std_uv) ** 2))


def counts_to_voltage_uv(counts: np.ndarray, gain_uv_per_count: np.ndarray,
                         offset_uv: np.ndarray | None = None) -> np.ndarray:
    """Apply explicit channel gains once; original integer input is never mutated."""
    raw = np.asarray(counts)
    gain = np.asarray(gain_uv_per_count, dtype=np.float64)
    if raw.ndim != 2 or not np.issubdtype(raw.dtype, np.integer) or gain.shape != (raw.shape[1],):
        raise ValueError("Expected integer [samples,channels] counts and channel gains")
    offset = np.zeros(raw.shape[1]) if offset_uv is None else np.asarray(offset_uv, dtype=np.float64)
    if offset.shape != gain.shape or not np.all(np.isfinite(gain)) or np.any(gain <= 0) or not np.all(np.isfinite(offset)):
        raise ValueError("Gains must be positive finite and offsets finite per channel")
    return raw.astype(np.float64) * gain + offset


def _residual_loss(residual: np.ndarray, sigma: np.ndarray) -> float:
    return float(0.5 * np.sum((residual / sigma) ** 2))


def _best_offset(recording: Recording, templates: np.ndarray, residual: np.ndarray,
                 event: Event, config: SolverConfig) -> tuple[Event, float]:
    template = templates[event.unit_id]

    def candidate(offset: float) -> tuple[float, float]:
        trial = Event(event.unit_id, event.sample_index, float(offset), 1.0)
        start, stop, wave = event_stencil(template, trial)
        owning_segment(start, stop, recording.segments)
        mask = recording.valid_mask[start:stop]
        weights = mask / recording.noise_std_uv ** 2
        denominator = float(np.sum(weights * wave ** 2))
        numerator = float(np.sum(residual[start:stop] * wave / recording.noise_std_uv ** 2))
        amplitude = max(0.0, numerator / denominator) if denominator > 0 else 0.0
        gain = amplitude * numerator - 0.5 * amplitude * amplitude * denominator
        return amplitude, gain

    upper = np.nextafter(0.5, 0.0)
    solution = minimize_scalar(lambda x: -candidate(float(x))[1], bounds=(-0.5, upper),
                               method="bounded", options={"xatol": config.fractional_tolerance, "maxiter": 80})
    # Include the previous state and endpoints: the interpolation objective is piecewise.
    offsets = [event.fractional_offset, -0.5, 0.0, upper, float(solution.x)]
    choices = [(candidate(offset)[1], -abs(offset), -offset, offset, candidate(offset)[0]) for offset in offsets]
    _, _, _, offset, amplitude = max(choices)
    fitted = Event(event.unit_id, event.sample_index, offset, amplitude)
    return fitted, candidate(offset)[1]


def _update_residual(recording: Recording, templates: np.ndarray, residual: np.ndarray,
                     event: Event, sign: float) -> None:
    start, stop, wave = event_stencil(templates[event.unit_id], event)
    residual[start:stop] += sign * event.amplitude_uv * wave * recording.valid_mask[start:stop]


def _refine(recording: Recording, templates: np.ndarray, residual: np.ndarray,
            events: list[Event], config: SolverConfig) -> None:
    for _ in range(config.refinement_sweeps):
        for i, current in enumerate(events):
            _update_residual(recording, templates, residual, current, +1.0)
            proposed, _ = _best_offset(recording, templates, residual, current, config)
            # Fixed integer centers in this reference; production refinement can move stencils.
            events[i] = proposed
            _update_residual(recording, templates, residual, proposed, -1.0)


def fit_fixed_templates(recording: Recording, templates: np.ndarray,
                        config: SolverConfig | None = None) -> FitResult:
    """Deterministic greedy selection plus conditional amplitude/subsample refinement.

    Inputs do not include truth. Template identities are supplied dictionary labels;
    inferring the dictionary, unit count and motion remains implementation work.
    min_gain is an uncalibrated Gaussian objective improvement threshold.
    """
    config = config or SolverConfig()
    t = validate_templates(templates, recording.voltage_uv.shape[1])
    residual = np.where(recording.valid_mask, recording.voltage_uv, 0.0).copy()
    n_samples, n_channels = residual.shape
    support = t.shape[1]
    half = support // 2
    valid_center = np.zeros(n_samples, dtype=bool)
    center_time_seconds = np.empty(n_samples, dtype=np.float64)
    for segment in recording.segments:
        center_time_seconds[segment.start:segment.stop] = (
            segment.start_time_seconds
            + np.arange(segment.stop - segment.start, dtype=np.float64) / recording.sampling_rate_hz
        )
        if segment.stop - segment.start >= support + 2:
            valid_center[segment.start + half + 1: segment.stop - half - 1] = True
    observed_fraction = correlate(recording.valid_mask.mean(axis=1), np.ones(support + 2), mode="same", method="direct") / (support + 2)
    valid_center &= observed_fraction >= config.min_valid_fraction
    inverse_variance = 1.0 / recording.noise_std_uv ** 2
    denominators = np.empty((len(t), n_samples))
    for unit in range(len(t)):
        denominators[unit] = sum(
            correlate(recording.valid_mask[:, c].astype(float) * inverse_variance[c],
                      t[unit, :, c] ** 2, mode="same", method="direct")
            for c in range(n_channels)
        )
    events: list[Event] = []
    history = [_residual_loss(residual, recording.noise_std_uv)]
    reason = "max_events_reached"
    refractory_seconds = config.refractory_ms / 1000.0
    half_sample_seconds = 0.5 / recording.sampling_rate_hz
    for _ in range(config.max_events):
        gains = np.full((len(t), n_samples), -np.inf)
        for unit in range(len(t)):
            numerator = sum(correlate(residual[:, c] * inverse_variance[c], t[unit, :, c],
                                      mode="same", method="direct") for c in range(n_channels))
            okay = valid_center & (denominators[unit] > 0) & (numerator > 0)
            for event in events:
                if event.unit_id == unit:
                    # Reference segments share one clock. Use physical time across
                    # boundaries: concatenated storage distance is not elapsed time.
                    # Include half a sample for the candidate's possible fractional shift.
                    event_time = recording.time_seconds(event.position)
                    okay &= np.abs(center_time_seconds - event_time) > refractory_seconds + half_sample_seconds
            gains[unit, okay] = 0.5 * numerator[okay] ** 2 / denominators[unit, okay]
        flat = int(np.argmax(gains))  # Stable row-major unit/sample tie break.
        unit, center = np.unravel_index(flat, gains.shape)
        if not np.isfinite(gains[unit, center]) or gains[unit, center] < config.min_gain:
            reason = "gain_below_threshold"
            break
        event, refined_gain = _best_offset(recording, t, residual, Event(int(unit), int(center), 0.0, 1.0), config)
        if refined_gain < config.min_gain:
            reason = "refined_gain_below_threshold"
            break
        events.append(event)
        _update_residual(recording, t, residual, event, -1.0)
        _refine(recording, t, residual, events, config)
        history.append(_residual_loss(residual, recording.noise_std_uv))
    events.sort(key=lambda event: (event.position, event.unit_id))
    _refine(recording, t, residual, events, config)
    events.sort(key=lambda event: (event.position, event.unit_id))
    history.append(_residual_loss(residual, recording.noise_std_uv))
    deltas = []
    final_loss = _residual_loss(residual, recording.noise_std_uv)
    for event in events:
        start, stop, wave = event_stencil(t[event.unit_id], event)
        local = residual[start:stop]
        removed = local + event.amplitude_uv * wave * recording.valid_mask[start:stop]
        delta = _residual_loss(removed, recording.noise_std_uv) - _residual_loss(local, recording.noise_std_uv)
        deltas.append(max(0.0, delta))
    # final_loss is already in history; no calibrated confidence is computed.
    assert np.isfinite(final_loss)
    return FitResult(tuple(events), tuple(history), reason, tuple(deltas))
