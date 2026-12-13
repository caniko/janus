"""Readers own HDF5/file handles; callers own supplied streams. Blocks own detached windows."""
from bisect import bisect_right
from contextlib import ExitStack
from pathlib import Path
from struct import Struct

import numpy as np

from .contracts import Block, Clock, finite, identifiers, unique_ids

HEADER = 16384
RECORD = Struct('<QIII')
STRIDE = RECORD.size + 1024


def _columns(length, start, stop, available, requested):
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= length:
        raise ValueError('read crosses segment boundary')
    return [available.index(x) for x in unique_ids(requested)]


def _index(stream):
    header = stream.read(HEADER).rstrip(b'\0').decode('latin1')
    fields = {}
    for line in header.splitlines():
        pair = line.split(maxsplit=1)
        if pair and pair[0] in ('-ADBitVolts', '-ADChannel', '-SamplingFrequency', '-InputInverted'):
            if len(pair) != 2 or pair[0] in fields:
                raise ValueError('ambiguous NCS metadata')
            fields[pair[0]] = pair[1].strip()
    gain = float(fields.get('-ADBitVolts', 'nan')) * 1e6
    finite(gain, positive=True)
    n, tail = divmod(stream.seek(0, 2)-HEADER, STRIDE)
    if n <= 0 or tail:
        raise ValueError('truncated NCS file')
    records = []
    for i in range(n):
        stream.seek(HEADER + i*STRIDE)
        timestamp, channel, rate, count = RECORD.unpack(stream.read(RECORD.size))
        if i == 0:
            source = channel
            if (int(fields.get('-ADChannel', channel)) != channel
                    or float(fields.get('-SamplingFrequency', rate)) != rate):
                raise ValueError('NCS header/record mismatch')
        if not rate or count > 512 or channel != source:
            raise ValueError('invalid NCS record')
        records.append((timestamp, rate, count))
    return str(source), gain, fields, records


class NCS(ExitStack):
    """One synchronized group. Refuse unequal coverage rather than padding or reordering."""
    def __init__(self, paths, *, clock_id, group_id):
        super().__init__()
        identifiers(clock_id, group_id)
        self.group = group_id
        self.paths = tuple(map(Path, paths))
        with ExitStack() as stack:
            self.files = [stack.enter_context(p.open('rb', buffering=0)) for p in self.paths]
            index = [_index(f) for f in self.files]
            self.channel_ids = unique_ids([x[0] for x in index])
            self.gains = tuple(x[1] for x in index)
            self.headers = tuple(x[2] for x in index)  # stored polarity; no display inversion
            self.records = index[0][3]
            if any(x[3] != self.records for x in index[1:]):
                raise ValueError('unsynchronized NCS channels')
            self.clocks, self.offsets, self.reasons = {}, {}, {}
            reason = 'start'
            origin = length = 0
            for i, (ts, rate, count) in enumerate(self.records):
                if count == 0:
                    reason = 'empty record'
                    continue
                if not reason:
                    previous, previous_rate, _ = self.records[i-1]
                    if rate != previous_rate:
                        reason = 'rate change'
                    elif ts <= previous:
                        reason = 'reset'
                    elif abs((ts-origin)*rate - length*1_000_000) > rate:
                        reason = 'timestamp discontinuity (>1 us)'
                if reason:
                    sid = str(len(self.offsets))
                    self.reasons[sid] = reason
                    self.offsets[sid] = []
                    origin, length, reason = ts, 0, ''
                self.offsets[sid].append((length, i))
                length += count
                self.clocks[sid] = Clock(sid, clock_id, length, origin/1e6, float(rate))
            if not self.clocks:
                raise ValueError('no valid frames')
            self.enter_context(stack.pop_all())

    def read(self, segment_id, start, stop, channel_ids):
        clock = self.clocks[segment_id]
        cols = _columns(clock.length, start, stop, self.channel_ids, channel_ids)
        raw = np.empty((stop-start, len(cols)), dtype='<i2')
        offsets = self.offsets[segment_id]
        j = bisect_right(offsets, start, key=lambda x: x[0])-1
        pos = start
        while pos < stop:
            base, record = offsets[j]
            end = min(stop, base + self.records[record][2])
            for col, source in enumerate(cols):
                stream = self.files[source]
                stream.seek(HEADER + record*STRIDE + RECORD.size + (pos-base)*2)
                raw[pos-start:end-start, col] = np.frombuffer(stream.read((end-pos)*2), dtype='<i2')
            pos, j = end, j+1
        valid = (raw != -32768) & (raw != 32767)
        return Block(clock, start, tuple(channel_ids), (self.group,)*len(cols), raw, valid,
                     tuple(self.gains[i] for i in cols), (0.,)*len(cols))


def _local(group, path):
    import h5py
    for name in path.strip('/').split('/'):
        if not isinstance(group.get(name, getlink=True), h5py.HardLink):
            raise ValueError(f'missing or indirect NWB path: {path}')
        group = group[name]
        if isinstance(group, h5py.Dataset) and (group.is_virtual or group.external):
            raise ValueError('external dataset storage is disabled')
    return group


class NWB(ExitStack):
    """Index only the requested prefix. Explicit times need a maximum within-run interval."""
    def __init__(self, path, series_path, *, role, max_step_s=None, prefix_frames=None):
        import h5py
        super().__init__()
        if not series_path.startswith('/') or role not in ('raw', 'ap', 'lfp'):
            raise ValueError('select an absolute series path and signal role')
        self.role, self.series_path = role, series_path
        with ExitStack() as stack:
            f = stack.enter_context(h5py.File(path, 'r'))
            series = _local(f, series_path)
            if series.attrs.get('neurodata_type') != 'ElectricalSeries':
                raise ValueError('not an ElectricalSeries')
            self.data = d = _local(series, 'data')
            self.filtering = series.attrs.get('filtering', 'unknown')
            if d.attrs.get('unit') != 'volts' or d.ndim not in (1, 2) or not len(d):
                raise ValueError('expected nonempty time by electrode data in volts')
            length = len(d) if prefix_frames is None else prefix_frames
            if type(length) is not int or not 1 <= length <= len(d):
                raise ValueError('invalid series prefix')
            n = d.shape[1] if d.ndim == 2 else 1
            region = _local(series, 'electrodes')
            table = _local(f, 'general/extracellular_ephys/electrodes')
            if (region.shape != (n,) or region.dtype.kind not in 'iu' or f[region.attrs['table']] != table):
                raise ValueError('invalid electrode region')
            ids, groups = _local(table, 'id'), _local(table, 'group_name').asstr()
            self.rows = tuple(map(int, region[:]))
            if any(not 0 <= i < len(ids) for i in self.rows):
                raise ValueError('unmapped electrode')
            self.channel_ids = unique_ids([str(ids[i]) for i in self.rows])
            self.groups = tuple(groups[i] for i in self.rows)
            cc = _local(series, 'channel_conversion') if 'channel_conversion' in series else np.ones(n)
            if cc.shape != (n,):
                raise ValueError('bad channel conversion')
            conversion = float(d.attrs['conversion'])
            finite(conversion, positive=True)
            self.gains = tuple(float(x)*conversion*1e6 for x in cc)
            self.offset = float(d.attrs.get('offset', 0.))*1e6
            finite(self.offset)
            for gain in self.gains:
                finite(gain, positive=True)
            self.reference = _local(f, 'timestamps_reference_time').asstr()[()]
            self.max_step_s = max_step_s
            if ('timestamps' in series) == ('starting_time' in series):
                raise ValueError('select exactly one NWB clock')
            self.times = None
            edges = [0]
            if 'timestamps' in series:
                finite(max_step_s, positive=True)
                self.times = times = _local(series, 'timestamps')
                if times.shape != (len(d),) or times.attrs.get('unit') != 'seconds':
                    raise ValueError('timestamp length or units')
                for i in range(1, length, 8192):
                    part = times[i-1:min(length, i+8192)]
                    if not np.isfinite(part).all():
                        raise ValueError('nonfinite timestamp')
                    dt = np.diff(part)
                    edges.extend((i+np.flatnonzero((dt <= 0) | (dt > max_step_s))).tolist())
            else:
                t = _local(series, 'starting_time')
                if t.attrs.get('unit') != 'seconds':
                    raise ValueError('time units')
                self.regular = Clock('0', self.reference, length, float(t[()]), float(t.attrs['rate']))
            edges.append(length)
            self.intervals = {str(i): pair for i, pair in enumerate(zip(edges, edges[1:]))}
            self.enter_context(stack.pop_all())

    def read(self, segment_id, start, stop, channel_ids):
        base, end = self.intervals[segment_id]
        cols = _columns(end-base, start, stop, self.channel_ids, channel_ids)
        rows = slice(base+start, base+stop)
        if self.times is None:
            clock = self.regular
        else:
            lo = max(0, start-1)
            t = self.times[base+lo:min(end, base+stop+1)].astype(np.float64, copy=False)
            clock = Clock(segment_id, self.reference, end-base, float(self.times[base]), None, t, lo)
        raw = np.empty((stop-start, len(cols)), dtype=self.data.dtype)
        for col, source in enumerate(cols):
            raw[:, col] = self.data[rows, source] if self.data.ndim == 2 else self.data[rows]
        return Block(clock, start, tuple(channel_ids), tuple(self.groups[i] for i in cols), raw,
                     np.isfinite(raw), tuple(self.gains[i] for i in cols), (self.offset,)*len(cols))
