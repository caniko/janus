"""Measured-voltage boundary. No storage indices or implicit clock conversions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import floor, isfinite
from numbers import Real
from typing import Protocol

import numpy as np

CONVENTION = 'relative_to_unit_baseline'
GAUGE = 'unit_l2_reference_grid_median_log_v1'


def identifiers(*values):
    if not values or any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError('expected nonempty identifiers')


def unique_ids(values):
    if not isinstance(values, (tuple, list)):
        raise ValueError('expected an ordered ID sequence')
    identifiers(*values)
    if len(set(values)) != len(values):
        raise ValueError('duplicate IDs')
    return tuple(values)


def finite(value, *, positive=False):
    if (not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value)
            or (positive and value <= 0)):
        raise ValueError('invalid physical quantity')


def canonical(position: float) -> tuple[int, float]:
    finite(position)
    index = floor(position + 0.5)
    return index, position - index


@dataclass(frozen=True)
class Clock:
    segment_id: str
    clock_id: str
    length: int
    origin_s: float
    rate_hz: float | None
    timestamps: np.ndarray | None = None
    timestamp_start: int = 0

    def __post_init__(self):
        identifiers(self.segment_id, self.clock_id)
        finite(self.origin_s)
        if type(self.length) is not int or self.length < 1:
            raise ValueError('invalid frame count')
        if type(self.timestamp_start) is not int or not 0 <= self.timestamp_start < self.length:
            raise ValueError('bad timestamp window')
        if self.timestamps is None:
            finite(self.rate_hz, positive=True)
        else:
            t = self.timestamps
            if (self.rate_hz is not None or t.dtype != np.float64 or t.ndim != 1
                    or not 0 < len(t) <= self.length - self.timestamp_start
                    or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
                    or (self.timestamp_start == 0 and self.origin_s != t[0])
                    or (self.timestamp_start > 0 and self.origin_s >= t[0])):
                raise ValueError('invalid explicit clock')

    def seconds(self, index: int, offset: float = 0.) -> float:
        finite(offset)
        q = index + offset
        if (type(index) is not int or not 0 <= index < self.length or not -0.5 <= offset < 0.5
                or not 0 <= q < self.length):
            raise ValueError('noncanonical or out-of-segment position')
        if self.timestamps is None:
            return self.origin_s + q / self.rate_hz
        q -= self.timestamp_start
        if not 0 <= q <= len(self.timestamps) - 1:
            raise ValueError('cannot extrapolate explicit times')
        i = floor(q)
        t = self.timestamps
        return float(t[i] if q == i else t[i] + (q-i)*(t[i+1]-t[i]))


@dataclass(frozen=True)
class Block:
    clock: Clock
    start: int
    channel_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    raw: np.ndarray
    valid: np.ndarray
    gain_uv: tuple[float, ...]
    offset_uv: tuple[float, ...]
    operator_id: str = 'measured_uv'

    def __post_init__(self):
        identifiers(self.operator_id, *self.group_ids)
        n = len(unique_ids(self.channel_ids))
        if (self.raw.dtype.kind not in 'iuf' or self.raw.ndim != 2 or self.raw.shape[1] != n
                or self.valid.dtype != bool or self.valid.shape != self.raw.shape
                or type(self.start) is not int or not 0 <= self.start < self.stop <= self.clock.length
                or any(len(x) != n for x in (self.group_ids, self.gain_uv, self.offset_uv))):
            raise ValueError('bad interval, shape, dtype or channel mapping')
        if self.clock.timestamps is not None:
            self.clock.seconds(self.start)
            self.clock.seconds(self.stop - 1)
        for g, b in zip(self.gain_uv, self.offset_uv):
            finite(g, positive=True)
            finite(b)
        if self.raw.dtype.kind == 'f' and not np.isfinite(self.raw[self.valid]).all():
            raise ValueError('nonfinite observation')

    @property
    def stop(self):
        return self.start + len(self.raw)

    def voltage(self) -> np.ndarray:
        y = np.full(self.raw.shape, np.nan)
        with np.errstate(over='raise', invalid='raise'):
            np.multiply(self.raw, self.gain_uv, out=y, where=self.valid, dtype=np.float64)
            np.add(y, self.offset_uv, out=y, where=self.valid)
        return y


class Source(Protocol):
    def read(self, segment_id: str, start: int, stop: int, channel_ids: tuple[str, ...]) -> Block: ...


@dataclass(frozen=True, kw_only=True)
class Row:
    unit_id: str
    template_version: str
    schema_version: int = 2
    amplitude_convention: str = CONVENTION
    amplitude_gauge_id: str = GAUGE

    def __post_init__(self):
        identifiers(self.unit_id, self.template_version)
        if (type(self.schema_version) is not int or self.schema_version != 2
                or self.amplitude_convention != CONVENTION or self.amplitude_gauge_id != GAUGE):
            raise ValueError('unsupported schema or amplitude convention')

    @classmethod
    def parse(cls, row):
        if not isinstance(row, dict) or set(row) != {f.name for f in fields(cls)}:
            raise ValueError('expected exact production-v2 fields')
        return cls(**row)

    @property
    def key(self):
        return self.unit_id, self.template_version


@dataclass(frozen=True, kw_only=True)
class Unit(Row):
    baseline_amplitude_uv: float
    reference_grid_id: str
    baseline_status: str
    calibration_record_id: str
    support_channel_ids: tuple[str, ...]
    group_ids: tuple[str, ...]

    def __post_init__(self):
        super().__post_init__()
        finite(self.baseline_amplitude_uv, positive=True)
        identifiers(self.reference_grid_id, self.calibration_record_id)
        if self.baseline_status not in ('estimated', 'declared_reference'):
            raise ValueError('unknown calibration status')
        for name in ('support_channel_ids', 'group_ids'):
            object.__setattr__(self, name, unique_ids(getattr(self, name)))


@dataclass(frozen=True, kw_only=True)
class Event(Row):
    event_id: str
    segment_id: str
    clock_id: str
    sample_index: int
    fractional_offset: float
    time_seconds: float
    amplitude_rel: float
    status: str
    sample_index_scope: str = 'segment_local'

    def __post_init__(self):
        super().__post_init__()
        identifiers(self.event_id, self.segment_id, self.clock_id)
        finite(self.amplitude_rel, positive=True)
        finite(self.time_seconds)
        finite(self.fractional_offset)
        if (self.status not in ('assigned', 'provisional') or self.sample_index_scope != 'segment_local'
                or type(self.sample_index) is not int or self.sample_index < 0
                or not -0.5 <= self.fractional_offset < 0.5):
            raise ValueError('invalid active event')

    def validate(self, clock: Clock, unit: Unit):
        if (self.key != unit.key or self.segment_id != clock.segment_id or self.clock_id != clock.clock_id
                or abs(clock.seconds(self.sample_index, self.fractional_offset) - self.time_seconds) > 1e-12):
            raise ValueError('event disagrees with unit version or source clock')
        finite(self.amplitude_rel * unit.baseline_amplitude_uv, positive=True)


def payload(units, events):
    return dict(schema_version=2, amplitude_convention=CONVENTION,
                units=[asdict(u) for u in units], events=[asdict(e) for e in events])


def parse(data: dict, clocks: tuple[Clock, ...], channel_groups: dict[str, str]):
    if (set(data) != {'schema_version', 'amplitude_convention', 'units', 'events'}
            or type(data['schema_version']) is not int or data['schema_version'] != 2
            or data['amplitude_convention'] != CONVENTION
            or not all(isinstance(data[k], list) for k in ('units', 'events'))):
        raise ValueError('not a production table')
    times = {c.segment_id: c for c in clocks}
    units = tuple(Unit.parse(x) for x in data['units'])
    events = tuple(Event.parse(x) for x in data['events'])
    bank = {u.key: u for u in units}
    if (not times or len(times) != len(clocks) or len(bank) != len(units)
            or len({e.event_id for e in events}) != len(events)):
        raise ValueError('missing or duplicate keys')
    for u in units:
        if set(u.group_ids) != {channel_groups.get(c) for c in u.support_channel_ids}:
            raise ValueError('support/group mismatch')
    for e in events:
        if e.key not in bank or e.segment_id not in times:
            raise ValueError('unresolved unit version or segment')
        e.validate(times[e.segment_id], bank[e.key])
    return units, events
