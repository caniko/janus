"""Janus curation interchange (janus-bundle/v1), independent of Phy.

``export_bundle`` takes a wideband.Ring and a calibrated, valid regular Block,
or a tuple of Rings in block order. A single Ring spanning distinct segment
IDs is partitioned by segment (disambiguate repeated trace IDs with segment_id).
All blocks must share rate, contact order and groups; a bank key must mean the
same calibrated waveform throughout. An empty bank has a zero-length window.
Metadata is JSON, with optional channel_positions_um (two or three columns;
missing positions are marked unknown, not inferred). event_flags may supply
pin/refit bits by source ID, or a list of such dictionaries in segment order.

Wire indices are dense, in first occurrence order. event_ids.json maps each
wire event/seed ID to (segment_id, source_event_id), including alternatives.
segments.json records the native clock and source_start_sample separately from
the concatenated start_sample. All wire windows are segment-local, half open.
The dominant coefficient contact supplies the group for coincidence flags
when a template spans groups. CMR is a derived view, not stored voltage.

``validate_bundle`` checks immutable files and returns the manifest. Hashes
check consistency, not authenticity. ``reconstruct_voltage`` renders float64
windows from the float32 wire data, without Torch or the original fit. Native
residual norms precede quantization; export requires relative residual error
below 1e-4 per segment (exact zero for a zero reference). Unscored selections
and losing subsets without optimized events are evidence, not replayable edits.
Singleton deltas are relative to the null; alternative deltas to the selection.

``import_curation`` requires the original fit. It replays a journal in memory,
never writes back, and applies recorded refit patches without solving again.
Unpatched physical requests require explicit opt-in to a local refit. Original
discovery, seed and solver trace records remain evidence.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import hypot, isfinite
from pathlib import Path

import numpy as np

from .contracts import Block, Clock, Event, Unit, identifiers, unique_ids


_SCHEMA = 'janus-bundle/v1'
_COLUMNS = dict(event_id='<i8', segment_id='<u4', sample_index='<i8', fractional_offset='<f4',
                amplitude_rel='<f4', unit_idx='<i4', template_version_idx='<i4',
                component_id='<i8', flags='<u2')
_VIEWS = dict(spike_band=dict(dtype='float32', scale_uv=1.0, available=True),
              cmr=dict(dtype='float32', derived_on_gpu=True, available=True))
_CAPABILITIES = dict(multi_segment=True, sub_sample_times=True, multi_version_templates=True)
_STATUSES = ('resolved', 'ambiguous', 'abstained', 'truncated')
_SIDECARS = ('segments.json', 'template_versions.json', 'event_ids.json',
             'components.jsonl', 'components.idx.npy')


class CurationImportError(ValueError):
    """Rejected bundle or edit; code, line, seq and kind locate the failure."""

    def __init__(self, code, message, *, line=None, seq=None, kind=None):
        self.code, self.message = code, message
        self.line, self.seq, self.kind = line, seq, kind
        where = '' if line is None else f' line {line} (seq={seq}, kind={kind})'
        super().__init__(f'{code}{where}: {message}')


@dataclass(frozen=True)
class CuratedFit:
    """Native fit and correspondence, including inactive source IDs.

    event_ids and segment_ids map wire event_id to Janus string and wire
    segment. unit_assignments and template_assignments map *active* wire
    event_id to curated unit_idx and original template_version_idx. unit_ids
    and template_keys resolve these indices. Labels are keyed by unit_idx.
    deferred_physical records requests executed locally; refit_receipts holds
    the corresponding replayable ApplyRefitPatch commands, in execution order.
    """
    fit: object
    labels: dict[int, str]
    notes: list[dict]
    deferred_physical: list[dict]
    event_ids: dict[int, str]
    segment_ids: dict[int, int]
    unit_assignments: dict[int, int]
    template_assignments: dict[int, int]
    unit_ids: dict[int, str]
    template_keys: dict[int, tuple[str, str]]
    refit_receipts: list[dict] = field(default_factory=list)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(x, name, limit=1 << 63):
    _check(type(x) is int and 0 <= x < limit, f'invalid {name}: {x!r}')
    return x


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def _json_value(x):
    if isinstance(x, (Unit, Event)):
        return vars(x)
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f'not JSON: {type(x).__name__}')


def _encode(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False, default=_json_value,
                       separators=(',', ':'), ensure_ascii=False)+'\n').encode('utf-8')


def _object(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs), 'duplicate JSON key')
    return result


def _finite_float(value):
    x = float(value)
    _check(isfinite(x), 'nonfinite JSON value')
    return x


def _decode(data):
    return json.loads(data, object_pairs_hook=_object, parse_constant=_finite_float,
                      parse_float=_finite_float)


def _hash(paths):
    h = sha256()
    for path in paths:
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1048576), b''):
                h.update(chunk)
    return h.hexdigest()


def _fit_digest(rings):
    # Bind replay to the unrounded native rows, including their accumulation order.
    h = sha256()
    for ring in rings:
        r = ring.refinement
        h.update(_encode(r.score_type))
        for table in (ring.units, ring.seeds, r.events, r.rejected, r.trace):
            h.update(_encode(len(table)))
            for row in table:
                h.update(_encode(row))
        for c in ring.coefficients:
            h.update(_encode(c.shape))
            h.update(np.ascontiguousarray(c, dtype='<f8'))
    return h.hexdigest()


def _rings(fit, segments):
    if isinstance(fit, tuple):
        _check(len(fit) == len(segments), 'expected one Ring per segment')
        return fit
    if len(segments) == 1:
        return (fit,)
    names = unique_ids([s['source_segment_id'] for s in segments])
    owners = {}
    r = fit.refinement
    for table in (fit.seeds, r.events, r.rejected):
        for e in table:
            _check(e.segment_id in names, 'unknown native segment')
            owners.setdefault(e.event_id, set()).add(e.segment_id)
    traces = {name: [] for name in names}
    for row in r.trace:
        candidates = set(names)
        if 'segment_id' in row:
            candidates.intersection_update([row['segment_id']])
        for key in row['ids']:
            candidates.intersection_update(owners[key])
        if len(candidates) > 1:
            for trial in row.get('alternatives', ()):
                for e in trial.get('events') or ():
                    candidates.intersection_update([e.segment_id])
        _check(len(candidates) == 1, 'ambiguous native component segment')
        traces[candidates.pop()].append(row)

    def partition(name):
        def local(table):
            return tuple(e for e in table if e.segment_id == name)
        refinement = replace(r, events=local(r.events), rejected=local(r.rejected), trace=tuple(traces[name]))
        return replace(fit, seeds=local(fit.seeds), refinement=refinement)
    return tuple(map(partition, names))


def _segments(blocks):
    first = blocks[0]
    segments, start = [], 0
    for i, b in enumerate(blocks):
        c = b.clock
        _check(b.operator_id == 'measured_uv' and b.valid.all() and c.rate_hz is not None
               and c.rate_hz == first.clock.rate_hz and b.channel_ids == first.channel_ids
               and b.group_ids == first.group_ids, 'expected valid measured voltage on a common regular grid')
        segments.append(dict(segment_id=i, start_sample=start, n_samples=len(b.raw),
                             path=f'segments/seg_{i:04d}.f32', source_segment_id=c.segment_id,
                             source_start_sample=b.start, clock_id=c.clock_id,
                             clock_length=c.length, origin_s=c.origin_s))
        start += len(b.raw)
    return segments


def _bank(rings, channels, groups):
    bank, units, versions, dominant = {}, {}, [], []
    k = 0
    for ring in rings:
        seen = set()
        for u, c in zip(ring.units, ring.coefficients, strict=True):
            _check(u.key not in seen, 'duplicate template key')
            seen.add(u.key)
            if u.key in bank:
                other, coeff = bank[u.key]
                _check(u == other and np.array_equal(c, coeff), 'conflicting shared template key')
                continue
            k = k or len(c)
            _check(c.shape == (k, len(channels)) and k >= 3 and k % 2 and c.dtype == np.float64
                   and np.isfinite(c).all() and c.any() and u.support_channel_ids == channels
                   and set(u.group_ids) <= set(groups), 'invalid common coefficient grid or contact order')
            bank[u.key] = u, c
            idx = units.setdefault(u.unit_id, len(units))
            versions.append(dict(template_version_idx=len(versions), unit_idx=idx, origin='janus', **vars(u)))
            dominant.append(u.group_ids[0] if len(u.group_ids) == 1 else groups[np.abs(c).argmax() % len(channels)])
    templates = np.empty((len(bank), k, len(channels)), dtype='<f4')
    for a, (u, c) in zip(templates, bank.values()):
        np.multiply(c, u.baseline_amplitude_uv, out=a)
        _check(np.isfinite(a).all() and a.any(), 'unrepresentable template')
    return versions, templates, dominant


def _cross_group(events, group, tolerance):
    # In each direction the closest event of a different group lies just
    # outside the current same-group run. Include both ends of a coincidence.
    ordered = sorted(events, key=lambda e: e.sample_index+e.fractional_offset)
    cross = set()
    for sequence in (ordered, reversed(ordered)):
        previous = other = None
        for e in sequence:
            if previous is not None and group[e.key] != group[previous.key]:
                other = previous
            if other is not None and abs(e.sample_index-other.sample_index +
                                         (e.fractional_offset-other.fractional_offset)) <= tolerance:
                cross.add(e.event_id)
            previous = e
    return cross


def _scored_trial(trial):
    # A synthetic selection may carry the trace's 'after' value, not a trial score.
    return trial.get('score') is not None and trial.get('status') != 'native_selection'


def _trials(row, selected, wire, event_fields):
    """Only a matching winner can borrow the optimized native parameters."""
    trials, choice = [], None
    changed = ('profile_selected' in row or 'before_ownership' in row
               or set(row.get('selected', selected)) != selected.keys())
    domain = set(row['ids'])
    after = None if changed else row.get('after')
    for trial in row.get('alternatives', ()):
        ids = trial['ids']
        seed_ids = set(ids)
        _check(len(seed_ids) == len(ids) and seed_ids <= domain, 'invalid trial seed IDs')
        score = trial.get('score')
        events = trial.get('events')
        if events is None and not ids:
            events = ()
        if (events is None and not changed and seed_ids == selected.keys()
                and (after is None or score == after)):
            events = [selected[key] for key in ids]
        exact = events is not None
        if exact:
            by_id = {e.event_id: e for e in events}
            _check(len(events) == len(ids) and by_id.keys() == seed_ids, 'trial event IDs do not match seed IDs')
            if by_id == selected and (choice is None or score == after):
                choice = len(trials)
        evidence = {k: v for k, v in trial.items() if k not in ('ids', 'events')}
        evidence.update(alt_idx=len(trials), score=score, seed_ids=[wire(i) for i in ids],
                        events=[event_fields(e) for e in events] if exact else [],
                        replayable=exact and _scored_trial(trial))
        if not exact:
            evidence['unavailable_reason'] = 'optimized_parameters_not_recorded'
        elif not evidence['replayable']:
            evidence['unavailable_reason'] = 'no_scored_trial'
        trials.append(evidence)
    if choice is None:
        # Incomplete support, post-solver ownership edits and alias abstentions
        # can leave a current selection with no corresponding scored trial.
        choice = len(trials)
        trials.append(dict(alt_idx=choice, score=after, seed_ids=[wire(i) for i in selected],
                           events=[event_fields(e) for e in selected.values()], replayable=False,
                           status='native_selection', unavailable_reason='no_scored_trial'))
    base = trials[choice]['score']
    for trial in trials:
        score = trial['score']
        trial.setdefault('loss_delta', score-base if score is not None and base is not None else None)
    return trials, choice


def _component(row, cid, sid, seeds, active, rejected, wire, event_fields, residual, half, start):
    ids = unique_ids(row['ids'])
    selected = {i: active[i] for i in ids if i in active}
    _check(all(i in seeds or i in active or i in rejected for i in ids), 'unknown component seed')
    status = row.get('status')
    ambiguous = status == 'ambiguous' or bool(row.get('flags'))
    truncated = bool(row.get('truncated')) or status in ('truncated', 'incomplete_support')
    if status not in _STATUSES:
        status = ('ambiguous' if ambiguous else 'truncated' if truncated else
                  'resolved' if selected else 'abstained')
    trials, choice = _trials(row, selected, wire, event_fields)
    scores = sorted(a['score'] for a in trials if a['score'] is not None)
    margin = scores[1]-scores[0] if len(scores) >= 2 else None
    null = next((a['score'] for a in trials if not a['seed_ids']), None)
    singleton = {a['seed_ids'][0]: a['score'] for a in trials if len(a['seed_ids']) == 1}
    discarded = []
    for i in ids:
        if i not in rejected:
            continue
        fields = event_fields(rejected[i])
        seed = fields.pop('event_id')
        loss = singleton.get(seed)
        delta = loss-null if loss is not None and null is not None else None
        reason = 'duplicate' if i in row.get('duplicates', {}) else 'abstained'
        discarded.append(dict(seed_id=seed, reason=reason, singleton_loss_delta=delta, **fields))
    ticks = [table[i].sample_index-start for table in (seeds, active, rejected) for i in ids if i in table]
    ticks.extend(e['sample_index'] for a in trials for e in a['events'])
    left = max(0, row.get('t_start', min(ticks)+start-half)-start)
    right = min(len(residual), row.get('t_stop', max(ticks)+start+half+1)-start)
    _check(left <= min(ticks) <= max(ticks) < right, 'component outside trace window')
    trace = {k: v for k, v in row.items() if k != 'alternatives'}
    energy = row.get('unexplained_residual_energy')
    if energy is None:
        window = residual[left:right]
        energy = float(np.einsum('ij,ij->', window, window))
    component = dict(component_id=cid, segment_id=sid, t_start=left, t_stop=right, status=status,
                     ambiguity_margin=row.get('ambiguity_margin', margin), unexplained_residual_energy=energy,
                     n_primary_seeds=row.get('n_primary_seeds', len(ids)-len(row.get('reserved', ()))),
                     selected_alternative_idx=choice, truncated=truncated,
                     alternatives=trials, rejected=discarded, seed_ids=[wire(i) for i in ids], trace=trace)
    return component, int(ambiguous) | (2 if truncated else 0)


def _project_segment(ring, block, sid, versions, dominant, templates, flags, sources, columns,
                     offsets, stream, voltage):
    from .inference.wideband import residual

    half = templates.shape[1]//2 + 2
    lookup = {(v['unit_id'], v['template_version']): v for v in versions}
    bank = {u.key: u for u in ring.units}
    numbers = {}

    def wire(key):
        if key not in numbers:
            numbers[key] = len(sources)
            sources.append(dict(event_id=len(sources), segment_id=sid, source_event_id=key))
        return numbers[key]

    def check_event(e):
        _check(e.key in bank and block.start <= e.sample_index < block.stop, 'event outside bank or block')
        e.validate(block.clock, bank[e.key])
        wire(e.event_id)

    def index(table):
        result = {}
        for e in table:
            check_event(e)
            _check(e.event_id not in result, 'duplicate native event ID')
            result[e.event_id] = e
        return result

    def fields(e):
        check_event(e)
        v = lookup[e.key]
        return dict(event_id=wire(e.event_id), unit_idx=v['unit_idx'],
                    template_version_idx=v['template_version_idx'], sample_index=e.sample_index-block.start,
                    fractional_offset=e.fractional_offset, amplitude_rel=e.amplitude_rel,
                    time_seconds=e.time_seconds, status=e.status)

    r = ring.refinement
    active, rejected, seeds = index(r.events), index(r.rejected), index(ring.seeds)
    _check(active.keys().isdisjoint(rejected), 'event both selected and rejected')
    _check(isinstance(flags, dict) and flags.keys() <= active.keys(), 'unknown event_flags ID')
    error = residual(block, ring)
    norm = float(np.linalg.norm(error))
    _check(isfinite(norm), 'nonfinite native residual')
    assigned = {}
    for row in r.trace:
        cid = len(offsets)
        component, bits = _component(row, cid, sid, seeds, active, rejected, wire, fields,
                                     error, half, block.start)
        component['score_type'] = r.score_type
        owned = set(component['seed_ids'])
        _check(owned.isdisjoint(assigned), 'event belongs to multiple components')
        for key in owned:
            assigned[key] = cid, bits
        data = _encode(component)
        offsets.append((stream.tell(), len(data)))
        stream.write(data)
    _check(all(wire(i) in assigned for i in rejected), 'rejected event missing component')
    cross = set()
    if len(set(dominant)) > 1:
        group = dict(zip(lookup, dominant, strict=True))
        cross = _cross_group(r.events, group, block.clock.rate_hz*3/10000)
    # Sort only the wire projection, never the native residual accumulation.
    for i, e in enumerate(sorted(r.events, key=lambda e: (e.sample_index, numbers[e.event_id]))):
        item = fields(e)
        cid, bits = assigned.get(item['event_id'], (-1, 0))
        extra = _integer(flags.get(e.event_id, 0), 'event flags', 32)
        _check(not extra & ~24, 'only pinned and pending-refit bits may be supplied')
        item.update(segment_id=sid, component_id=cid, flags=bits | extra | (4 if e.event_id in cross else 0))
        for name, column in columns.items():
            column[i] = item[name]
    frac, amp = columns['fractional_offset'], columns['amplitude_rel']
    # Nearest f32 to a canonical value just below .5 may be .5 itself.
    np.minimum(frac, np.nextafter(np.float32(.5), np.float32(0)), out=frac)
    _check(np.isfinite(amp).all() and (amp > 0).all(), 'unrepresentable amplitude')
    _check_residual(sid, voltage, templates, columns, error, norm)
    return norm


def _event_paths(root):
    return [root/'events'/(name+'.npy') for name in sorted(_COLUMNS)]


def _positions(metadata, n):
    if 'channel_positions_um' not in metadata:
        return [[0., 0., 0.] for _ in range(n)]
    xyz = np.asarray(metadata['channel_positions_um'], dtype=np.float64)
    _check(xyz.shape in ((n, 2), (n, 3)) and np.isfinite(xyz).all(), 'invalid channel_positions_um')
    if xyz.shape[1] == 2:
        xyz = np.pad(xyz, ((0, 0), (0, 1)))
    return xyz.tolist()


def _window(k):
    return dict(pre_samples=k//2, post_samples=k-k//2, n_samples=k)


def export_bundle(fit, blocks, out_dir, *, metadata=None) -> Path:
    """Write immutable data first, manifest last; never overwrite another bundle."""
    blocks = (blocks,) if isinstance(blocks, Block) else tuple(blocks)
    _check(blocks, 'no segments')
    first = blocks[0]
    d = len(first.channel_ids)
    metadata = dict(metadata or {})
    positions = _positions(metadata, d)
    known = 'channel_positions_um' in metadata
    metadata.pop('channel_positions_um', None)
    flags = metadata.pop('event_flags', {})
    if isinstance(flags, dict):
        flags = [flags]*len(blocks)
    segments = _segments(blocks)
    rings = _rings(fit, segments)
    versions, templates, dominant = _bank(rings, first.channel_ids, first.group_ids)
    k = templates.shape[1]
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    journals = ('curation_journal.jsonl', 'notes.jsonl')
    if any(p.name not in journals for p in root.iterdir()):
        raise FileExistsError(f'nonempty output directory: {root}')
    (root/'events').mkdir()
    (root/'segments').mkdir()
    np.save(root/'templates.npy', templates, allow_pickle=False)
    sources, offsets, norms, voltage_hashes = [], [], [], []
    count = sum(len(ring.refinement.events) for ring in rings)
    events = {name: np.empty(count, dtype=dtype) for name, dtype in _COLUMNS.items()}
    cursor = 0
    with (root/'components.jsonl').open('xb') as stream:
        for seg, block, ring, bits in zip(segments, blocks, rings, flags, strict=True):
            voltage = block.voltage().astype('<f4')
            _check(np.isfinite(voltage).all(), 'unrepresentable voltage')
            voltage.tofile(root/seg['path'])
            voltage_hashes.append(sha256(voltage).hexdigest())
            stop = cursor + len(ring.refinement.events)
            columns = {name: a[cursor:stop] for name, a in events.items()}
            norms.append(_project_segment(ring, block, seg['segment_id'], versions, dominant,
                                          templates, bits, sources, columns, offsets, stream, voltage))
            cursor = stop
            del voltage
    np.save(root/'components.idx.npy', np.asarray(offsets, dtype='<i8').reshape(-1, 2), allow_pickle=False)
    for name, table in zip(_SIDECARS[:3], (segments, versions, sources)):
        (root/name).write_bytes(_encode(table))
    for name, column in events.items():
        np.save(root/'events'/(name+'.npy'), column, allow_pickle=False)
    invariants = dict(events_sha256=_hash(_event_paths(root)), templates_sha256=_hash([root/'templates.npy']),
                      residual_l2_by_segment=norms, fit_sha256=_fit_digest(rings),
                      sidecars_sha256=_hash(root/p for p in _SIDECARS),
                      voltage_sha256=voltage_hashes)
    manifest = dict(schema=_SCHEMA, producer=dict(name='janus'), sampling_rate_hz=first.clock.rate_hz,
                    n_channels=d, channel_ids=first.channel_ids, channel_positions_um=positions,
                    channel_positions_known=known, channel_groups=first.group_ids,
                    views=_VIEWS, template_window=_window(k), capabilities=_CAPABILITIES,
                    invariants=invariants, metadata=metadata)
    for name in journals:
        if not (root/name).exists():
            (root/name).touch(exist_ok=False)
    (root/'manifest.json').write_bytes(_encode(manifest))
    return root


def _array(path, dtype, shape):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    _check(isinstance(a, np.memmap) and a.dtype == dtype and a.flags.c_contiguous
           and a.ndim == len(shape) and all(n is None or n == m for n, m in zip(shape, a.shape))
           and a.offset+a.nbytes == path.stat().st_size, f'invalid dtype, shape or size: {path.name}')
    return a


def _clock(segment, rate):
    return Clock(segment['source_segment_id'], segment['clock_id'], segment['clock_length'],
                 segment['origin_s'], rate)


@dataclass
class _Wire:
    root: Path
    manifest: dict
    segments: list
    templates: np.ndarray
    events: dict


def _wire(root):
    m = _decode((root/'manifest.json').read_bytes())
    _check(m['schema'] == _SCHEMA and m['producer']['name'] == 'janus'
           and all(all(m['views'][view][k] == v for k, v in required.items())
                   for view, required in _VIEWS.items())
           and all(m['capabilities'][k] is True for k in _CAPABILITIES), 'invalid bundle schema')
    d = _integer(m['n_channels'], 'n_channels')
    _check(len(unique_ids(m['channel_ids'])) == len(m['channel_groups']) == d, 'invalid channels')
    identifiers(*m['channel_groups'])
    _check(len(m['channel_positions_um']) == d and all(len(p) == 3 and all(map(_number, p))
           for p in m['channel_positions_um']), 'invalid channel positions')
    k = _integer(m['template_window']['n_samples'], 'template length')
    _check(all(m['template_window'][key] == n for key, n in _window(k).items())
           and (k == 0 or k >= 3 and k % 2), 'invalid template window')
    inv = m['invariants']
    segments = _decode((root/'segments.json').read_bytes())
    norms = inv['residual_l2_by_segment']
    _check(isinstance(segments, list) and segments and len(segments) == len(norms)
           and all(_number(x) and x >= 0 for x in norms), 'invalid segment norms')
    start = 0
    for i, s in enumerate(segments):
        clock = _clock(s, m['sampling_rate_hz'])
        n = _integer(s['n_samples'], 'n_samples')
        _check(n and _integer(s['segment_id'], 'segment_id', 1 << 32) == i
               and _integer(s['start_sample'], 'start_sample') == start
               and _integer(s['source_start_sample'], 'source_start_sample') + n <= clock.length
               and s['path'] == f'segments/seg_{i:04d}.f32'
               and (root/s['path']).stat().st_size == n*d*4, 'invalid segment or voltage size')
        start += n
    _check(_hash([root/'templates.npy']) == inv['templates_sha256'], 'templates_sha256 mismatch')
    _check(_hash(_event_paths(root)) == inv['events_sha256'], 'events_sha256 mismatch')
    templates = _array(root/'templates.npy', '<f4', (None, k, d))
    _check(bool(len(templates)) == bool(k) and np.isfinite(templates).all(), 'invalid templates')
    events = {}
    size = None
    for name, dtype in _COLUMNS.items():
        a = _array(root/'events'/(name+'.npy'), dtype, (size,))
        events[name] = a
        size = len(a)
    seg, t, ids = (events[key] for key in ('segment_id', 'sample_index', 'event_id'))
    amp, frac = events['amplitude_rel'], events['fractional_offset']
    ver = events['template_version_idx']
    _check((seg < len(segments)).all() and (t >= 0).all()
           and (t < np.asarray([s['n_samples'] for s in segments])[seg]).all()
           and (ids >= 0).all() and (ver >= 0).all() and (ver < len(templates)).all()
           and (events['unit_idx'] >= 0).all() and (events['component_id'] >= -1).all()
           and (events['flags'] < 32).all() and np.isfinite(amp).all() and (amp > 0).all()
           and (frac >= -.5).all() and (frac < .5).all(), 'invalid event columns')
    same = seg[1:] == seg[:-1]
    _check((seg[1:] >= seg[:-1]).all() and not np.any(same & ((t[1:] < t[:-1]) |
           ((t[1:] == t[:-1]) & (ids[1:] <= ids[:-1])))), 'unsorted events')
    return _Wire(root, m, segments, templates, events)


def _check_residual(sid, voltage, templates, columns, native, norm):
    # Bound the extra float64 workspace; reuse the prediction for both differences.
    step = max(1, (1 << 20) // voltage.shape[1])
    difference = 0.
    for start in range(0, len(voltage), step):
        stop = min(start + step, len(voltage))
        wire = _prediction(templates, columns, start, stop)
        np.subtract(voltage[start:stop], wire, out=wire)
        if norm == 0:
            _check(not wire.any() and not native[start:stop].any(),
                   f'segment {sid}: float32 wire residual must exactly match zero native residual')
        else:
            wire -= native[start:stop]
            difference = hypot(difference, np.linalg.norm(wire))
        del wire
    if norm:
        relative = difference / norm
        _check(relative < 1e-4, f'segment {sid}: float32 wire relative residual error {relative} must be < 1e-4')


def reconstruct_voltage(bundle_dir, segment_id, t_start, t_stop):
    """Return (prediction, residual) in µV on [t_start,t_stop), including tails."""
    data = _wire(Path(bundle_dir))
    segment_id, t_start, t_stop = (int(x) if isinstance(x, np.integer) else x
                                   for x in (segment_id, t_start, t_stop))
    s = data.segments[_integer(segment_id, 'segment_id', len(data.segments))]
    n, d = s['n_samples'], data.manifest['n_channels']
    _check(_integer(t_start, 't_start', n+1) <= _integer(t_stop, 't_stop', n+1), 'reversed window')
    if t_stop == t_start:
        return np.empty((0, d), dtype=np.float64), np.empty((0, d), dtype=np.float64)
    lo, hi = np.searchsorted(data.events['segment_id'], [segment_id, segment_id+1])
    columns = {name: a[lo:hi] for name, a in data.events.items()}
    prediction = _prediction(data.templates, columns, t_start, t_stop)
    voltage = np.memmap(data.root/s['path'], mode='r', dtype='<f4', shape=prediction.shape,
                        offset=t_start*d*4)
    return prediction, voltage-prediction


def _prediction(templates, a, t_start, t_stop):
    _, k, d = templates.shape
    prediction = np.zeros((t_stop-t_start, d), dtype=np.float64)
    start, stop = np.searchsorted(a['sample_index'], [t_start-k//2-2, t_stop+k//2+2])
    for i in range(start, stop):
        center = int(a['sample_index'][i])-t_start-k//2
        offset, amp = float(a['fractional_offset'][i]), float(a['amplitude_rel'][i])
        knots = templates[a['template_version_idx'][i]]
        for j in range(-2, 3):
            r = abs(j-offset)
            weight = (4+r*r*(3*r-6) if r < 1 else max(2-r, 0)**3)/6
            left = center+j
            first, last = max(0, -left), min(k, len(prediction)-left)
            if weight and first < last:
                prediction[left+first:left+last] += np.multiply(knots[first:last], amp*weight,
                                                                dtype=np.float64)
    return prediction


@dataclass
class _Bundle:
    data: _Wire
    versions: list
    sources: list
    index: np.ndarray

    def component(self, cid):
        start, length = self.index[_integer(cid, 'component_id', len(self.index))]
        with (self.data.root/'components.jsonl').open('rb') as f:
            f.seek(int(start))
            return _decode(f.read(int(length)))

    def native_event(self, sid, fields):
        s = self.data.segments[sid]
        version = self.versions[fields['template_version_idx']]
        return Event(event_id=self.sources[fields['event_id']]['source_event_id'],
                     unit_id=version['unit_id'], template_version=version['template_version'],
                     segment_id=s['source_segment_id'], clock_id=s['clock_id'],
                     sample_index=fields['sample_index']+s['source_start_sample'],
                     fractional_offset=fields['fractional_offset'], amplitude_rel=fields['amplitude_rel'],
                     time_seconds=fields['time_seconds'], status=fields['status'])


def _validate_trials(trials, seeds, verify, choice=None):
    _check(isinstance(trials, list), 'expected alternatives list')
    for j, trial in enumerate(trials):
        ids = _id_list(trial['seed_ids'], 'seed_ids', empty=True)
        _check(_integer(trial['alt_idx'], 'alt_idx') == j and type(trial['replayable']) is bool
               and ids <= seeds and isinstance(trial['events'], list)
               and all(trial[k] is None or _number(trial[k]) for k in ('score', 'loss_delta')),
               'invalid alternative')
        seen = set()
        for fields in trial['events']:
            key = verify(fields)
            _check(key not in seen, 'duplicate alternative event ID')
            seen.add(key)
        # Only score-only evidence may omit event rows.
        if trial['events'] or trial['replayable'] or j == choice:
            _check(seen == ids, 'alternative event IDs do not match seed IDs')


def _validate_components(bundle, active):
    data, versions, sources = bundle.data, bundle.versions, bundle.sources
    a = data.events
    owners = {}
    selected = set()
    clocks = [_clock(s, data.manifest['sampling_rate_hz']) for s in data.segments]
    with (data.root/'components.jsonl').open('rb') as f:
        for cid, (start, length) in enumerate(bundle.index):
            _check(start == f.tell(), 'invalid component offset')
            line = f.readline()
            _check(len(line) == length and line.endswith(b'\n'), 'invalid component length')
            row = _decode(line)
            sid = _integer(row['segment_id'], 'segment_id', len(clocks))
            left, right = row['t_start'], row['t_stop']
            _check(_integer(row['component_id'], 'component_id') == cid and row['status'] in _STATUSES
                   and _integer(left, 't_start') < _integer(right, 't_stop') <= data.segments[sid]['n_samples']
                   and all(row[k] is None or _number(row[k]) for k in
                           ('ambiguity_margin', 'unexplained_residual_energy')), 'invalid component')

            def own(key):
                _integer(key, 'event_id', len(sources))
                _check(sources[key]['segment_id'] == sid and owners.setdefault(key, cid) == cid,
                       'component source identity mismatch')
                return key

            def verify(fields):
                key = own(fields['event_id'])
                v = versions[_integer(fields['template_version_idx'], 'template_version_idx', len(versions))]
                _check(v['unit_idx'] == _integer(fields['unit_idx'], 'unit_idx')
                       and left <= _integer(fields['sample_index'], 'sample_index') < right,
                       'invalid component event')
                e = bundle.native_event(sid, fields)
                _check(abs(clocks[sid].seconds(e.sample_index, e.fractional_offset)-e.time_seconds) <= 1e-12,
                       'component clock mismatch')
                return key

            seeds = {own(key) for key in row['seed_ids']}
            _check(len(seeds) == len(row['seed_ids']) and _integer(row['n_primary_seeds'], 'n_primary_seeds')
                   <= len(seeds), 'invalid primary seed IDs')
            discarded = set()
            for entry in row['rejected']:
                key = verify(dict(entry, event_id=entry['seed_id']))
                _check(key in seeds and key not in discarded and key not in active
                       and (entry['singleton_loss_delta'] is None or _number(entry['singleton_loss_delta'])),
                       'invalid rejection')
                discarded.add(key)
            trials = row['alternatives']
            choice = _integer(row['selected_alternative_idx'], 'selected_alternative_idx', len(trials))
            _validate_trials(trials, seeds, verify, choice)
            for fields in trials[choice]['events']:
                key = fields['event_id']
                _check(key in active and a['component_id'][active[key]] == cid, 'missing selected event')
                _match_row(a, active[key], fields)
                selected.add(key)
        _check(not f.read(1), 'unindexed component data')
    for key, i in active.items():
        _check(key in selected or (a['component_id'][i] == -1 and key not in owners),
               'event/component identity mismatch')


def _match_row(a, i, fields):
    for k in ('sample_index', 'template_version_idx', 'unit_idx', 'amplitude_rel', 'fractional_offset'):
        x = fields[k]
        if k == 'fractional_offset':
            x = min(x, np.nextafter(np.float32(.5), np.float32(0)))
        _check(a[k][i] == a[k].dtype.type(x), f'event {k} mismatch')


def _open_bundle(root):
    data = _wire(root)
    inv = data.manifest['invariants']
    digest = inv['fit_sha256']
    _check(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
           'invalid native fit digest')
    _check(_hash(root/p for p in _SIDECARS) == inv['sidecars_sha256'], 'bundle sidecar digest mismatch')
    _check([_hash([root/s['path']]) for s in data.segments] == inv['voltage_sha256'], 'voltage digest mismatch')
    versions = _decode((root/'template_versions.json').read_bytes())
    sources = _decode((root/'event_ids.json').read_bytes())
    index = _array(root/'components.idx.npy', '<i8', (None, 2))
    _check(isinstance(versions, list) and len(versions) == len(data.templates)
           and isinstance(sources, list), 'invalid version or source table')
    units, keys = {}, set()
    for j, v in enumerate(versions):
        key = v['unit_id'], v['template_version']
        identifiers(*key, v['origin'])
        _check(_integer(v['template_version_idx'], 'template_version_idx') == j and key not in keys
               and units.setdefault(key[0], len(units)) == _integer(v['unit_idx'], 'unit_idx'),
               'template identity mismatch')
        keys.add(key)
    names = set()
    for j, source in enumerate(sources):
        sid = _integer(source['segment_id'], 'segment_id', len(data.segments))
        name = source['source_event_id']
        identifiers(name)
        _check(_integer(source['event_id'], 'event_id') == j and (sid, name) not in names,
               'duplicate or missing source identity')
        names.add((sid, name))
    a = data.events
    active = {}
    for i, value in enumerate(a['event_id']):
        key = int(value)
        _check(key not in active and key < len(sources) and sources[key]['segment_id'] == a['segment_id'][i]
               and versions[a['template_version_idx'][i]]['unit_idx'] == a['unit_idx'][i],
               'duplicate or mismatched event identity')
        active[key] = i
    bundle = _Bundle(data, versions, sources, index)
    _validate_components(bundle, active)
    return bundle


_BAD_INPUT = (OSError, EOFError, ValueError, TypeError, KeyError, IndexError, OverflowError)


def validate_bundle(bundle_dir):
    """Check schema, immutable digests, array layouts and referential integrity."""
    try:
        return _open_bundle(Path(bundle_dir)).data.manifest
    except _BAD_INPUT as exc:
        raise ValueError(f'invalid bundle: {exc}') from exc


_COMMANDS = {
    'LabelUnit': {'unit_idx', 'label'},
    'MergeUnits': {'source_unit_idxs', 'target_unit_idx'},
    'SplitUnit': {'source_unit_idx', 'event_ids', 'new_unit_idx'},
    'SelectAlternative': {'component_id', 'alt_idx'},
    'ResolveDuplicate': {'component_id', 'keep_event_ids', 'drop_event_ids', 'mode'},
    'SetNote': {'target_kind', 'target_id', 'text'},
}
_REQUESTS = {
    'RequestDeleteEvent': {'event_id'},
    'RequestRescueSpike': {'segment_id', 'sample_index', 'target_unit_idx', 'channel_hint'},
    'PromoteAbstention': {'component_id', 'seed_id', 'rejected_seed_id', 'target_unit_idx'},
}
_PATCH_FIELDS = {'segment_id', 't_start', 't_stop', 'refit_id', 'replaced_event_ids', 'new_events',
                 'alternatives', 'residual_l2_before', 'residual_l2_after', 'patch_sha256'}
_JOURNAL_PATCH_FIELDS = {'refit_id', 'component_id', 'replaced_event_ids', 'new_events',
                         'new_residual_l2', 'patch_sha256'}

def _id_list(values, field, *, empty=False):
    _check(isinstance(values, list) and (empty or values), f'expected {field} list')
    ids = {_integer(x, field) for x in values}
    _check(len(ids) == len(values), f'duplicate {field}')
    return ids


def _envelope(row, last):
    _check(set(row) == {'seq', 'timestamp_utc', 'author', 'class', 'kind', 'payload'},
           'invalid command envelope')
    _check(_integer(row['seq'], 'seq', 1 << 64) > last, 'seq must be strictly increasing')
    identifiers(row['author'], row['timestamp_utc'], row['kind'])
    stamp = datetime.fromisoformat(row['timestamp_utc'])
    _check('T' in row['timestamp_utc'] and stamp.utcoffset() == timedelta(0), 'expected UTC timestamp')
    kind, payload = row['kind'], row['payload']
    _check(isinstance(payload, dict), 'invalid command payload')
    if row['class'] == 'physical':
        if kind == 'ApplyRefitPatch':
            _check(set(payload) in (_PATCH_FIELDS, _JOURNAL_PATCH_FIELDS),
                   'invalid ApplyRefitPatch payload')
        else:
            _check(kind in _REQUESTS and payload.keys() <= _REQUESTS[kind] | {'t_start', 't_stop'},
                   'invalid physical request')
    else:
        _check(row['class'] == 'topological' and kind in _COMMANDS, 'unknown command class or kind')
        _check(set(payload) == _COMMANDS[kind], f'invalid {kind} payload')


def _bind(fit, bundle):
    """Verify native identity at original precision and bind immutable wire rows."""
    data = bundle.data
    rings = _rings(fit, data.segments)
    _check(_fit_digest(rings) == data.manifest['invariants']['fit_sha256'], 'native fit identity mismatch')
    native = {(sid, e.event_id): e for sid, ring in enumerate(rings) for e in ring.refinement.events}
    a = data.events
    active = {}
    for i, value in enumerate(a['event_id']):
        key = int(value)
        sid = int(a['segment_id'][i])
        seg = data.segments[sid]
        e = native.pop((sid, bundle.sources[key]['source_event_id']))
        v = bundle.versions[a['template_version_idx'][i]]
        _check((v['unit_id'], v['template_version']) == e.key and e.segment_id == seg['source_segment_id']
               and e.clock_id == seg['clock_id'], 'event source or template mismatch')
        _match_row(a, i, dict(sample_index=e.sample_index-seg['source_start_sample'],
                              fractional_offset=e.fractional_offset, amplitude_rel=e.amplitude_rel,
                              template_version_idx=v['template_version_idx'], unit_idx=v['unit_idx']))
        active[key] = e
    _check(not native, 'missing native event IDs')
    return active


class _Replay:
    def __init__(self, fit, bundle, active):
        self.bundle = bundle
        self.fit = fit
        self.active = active
        self.event_ids = {s['event_id']: s['source_event_id'] for s in bundle.sources}
        self.segment_ids = {s['event_id']: s['segment_id'] for s in bundle.sources}
        self.wire = {(self.segment_ids[i], name): i for i, name in self.event_ids.items()}
        self.unit_ids = {v['unit_idx']: v['unit_id'] for v in bundle.versions}
        self.keys = {v['template_version_idx']: (v['unit_id'], v['template_version']) for v in bundle.versions}
        self.labels, self.journal_notes = {}, {}
        self.deferred, self.receipts = [], []
        self.max_event_id = len(bundle.sources)-1
        self.members, self.assignment, self.version = {}, {}, {}
        self.changed = {}  # Wire overrides for journal edits; None marks a removed row.
        a = bundle.data.events
        for i, value in enumerate(a['event_id']):
            key = int(value)
            self.assignment[key] = int(a['unit_idx'][i])
            self.version[key] = int(a['template_version_idx'][i])
            cid = int(a['component_id'][i])
            if cid != -1:
                self.members.setdefault(cid, set()).add(key)

    def unit(self, idx):
        _check(_integer(idx, 'unit_idx', 1 << 31) in self.unit_ids, 'unknown unit_idx')
        return idx

    def note(self, row):
        target = _integer(row['target_id'], 'target_id')
        kind = row['target_kind']
        _check(isinstance(row['text'], str), 'expected note text')
        _check((kind == 'unit' and target in self.unit_ids)
               or (kind == 'event' and target in self.event_ids)
               or (kind == 'component' and target < len(self.bundle.index)), 'invalid note target')

    def apply(self, command):
        kind, p = command['kind'], command['payload']
        if kind == 'SetNote':
            self.note(p)
            self.journal_notes[command['seq']] = {**{k: v for k, v in command.items() if k != 'payload'}, **p}
        elif kind == 'LabelUnit':
            _check(p['label'] in ('good', 'mua', 'noise', 'unsorted'), 'invalid label')
            self.labels[self.unit(p['unit_idx'])] = p['label']
        elif kind == 'MergeUnits':
            sources = _id_list(p['source_unit_idxs'], 'source_unit_idxs')
            target = self.unit(p['target_unit_idx'])
            _check(sources <= self.unit_ids.keys() and sources-{target}, 'invalid merge sources')
            for key, unit in self.assignment.items():
                if unit in sources:
                    self.assignment[key] = target
        elif kind == 'SplitUnit':
            source = self.unit(p['source_unit_idx'])
            target = _integer(p['new_unit_idx'], 'new_unit_idx', 1 << 31)
            ids = _id_list(p['event_ids'], 'event_ids')
            _check(target not in self.unit_ids, 'new_unit_idx already exists')
            _check(all(self.assignment.get(i) == source for i in ids), 'missing event ID or wrong split source')
            name = f'curated:{target}'
            while name in self.unit_ids.values():
                name += ':split'
            self.unit_ids[target] = name
            for key in ids:
                self.assignment[key] = target
        elif kind == 'SelectAlternative':
            cid = p['component_id']
            component = self.bundle.component(cid)
            trials = component['alternatives']
            trial = trials[_integer(p['alt_idx'], 'alt_idx', len(trials))]
            _check(trial['replayable'] and _scored_trial(trial),
                   'scored optimized parameters unavailable for this alternative')
            self.drop(cid, self.members.get(cid, set()).copy())
            for fields in trial['events']:
                key = fields['event_id']
                _check(key not in self.active, 'duplicate event ID in selection')
                self.activate(fields, self.bundle.native_event(component['segment_id'], fields), cid)
        elif kind == 'ResolveDuplicate':
            cid = _integer(p['component_id'], 'component_id', len(self.bundle.index))
            keep = _id_list(p['keep_event_ids'], 'keep_event_ids')
            drop = _id_list(p['drop_event_ids'], 'drop_event_ids', empty=True)
            _check(keep.isdisjoint(drop) and keep | drop == self.members.get(cid, set()),
                   'duplicate resolution must partition the active component')
            _check((p['mode'] == 'single_unit' and len(keep) == 1) or
                   (p['mode'] == 'superposition' and len(keep) >= 2), 'invalid duplicate resolution mode')
            self.drop(cid, drop)

    def activate(self, fields, event, cid):
        key = fields['event_id']
        self.active[key] = event
        self.version[key] = fields['template_version_idx']
        self.assignment[key] = fields['unit_idx']
        if cid != -1:
            self.members.setdefault(cid, set()).add(key)
        self.changed[key] = dict(event_id=key, segment_id=self.segment_ids[key], component_id=cid,
                                 flags=fields.get('flags', 0), template_version_idx=self.version[key],
                                 unit_idx=self.assignment[key], sample_index=fields['sample_index'],
                                 fractional_offset=event.fractional_offset, amplitude_rel=event.amplitude_rel)

    def drop(self, cid, ids):
        for key in ids:
            del self.active[key], self.assignment[key], self.version[key]
            self.changed[key] = None
            if cid != -1:
                self.members[cid].remove(key)

    def refit_events(self, sid, start, stop):
        """Include fixed neighbors whose tails reach the padded voltage window."""
        margin = self.bundle.data.templates.shape[1]//2 + 2
        start -= 2*margin
        stop += 2*margin
        a = self.bundle.data.events
        lo = bisect_left(a['segment_id'], sid)
        hi = bisect_left(a['segment_id'], sid+1, lo)
        first = bisect_left(a['sample_index'], start, lo, hi)
        last = bisect_left(a['sample_index'], stop, first, hi)
        for i in range(first, last):
            if int(a['event_id'][i]) not in self.changed:
                row = {name: col[i].item() for name, col in a.items()}
                row['unit_idx'] = self.assignment[row['event_id']]
                yield row
        for row in self.changed.values():
            if row is not None and row['segment_id'] == sid and start <= row['sample_index'] < stop:
                yield dict(row, unit_idx=self.assignment[row['event_id']])

    def register(self, sid, key):
        name = f'refit:{key}'
        while (sid, name) in self.wire:
            name += ':refit'
        self.event_ids[key], self.segment_ids[key] = name, sid
        self.wire[sid, name] = key
        self.max_event_id = max(self.max_event_id, key)
        return name

    def patch(self, p):
        from .inference.local_refit import patch_digest

        data = self.bundle.data
        windowed = 'segment_id' in p
        identifiers(p['refit_id'])
        if windowed:
            sid = _integer(p['segment_id'], 'segment_id', len(data.segments))
            segment = data.segments[sid]
            start, stop = _window_bounds(data, sid, p)
            _check(p['patch_sha256'] == patch_digest(sid, start, stop, p), 'patch_sha256 mismatch')
            _check(all(_number(p[k]) and p[k] >= 0 for k in ('residual_l2_before', 'residual_l2_after')),
                   'invalid refit residual')
            seeds = _id_list(p['replaced_event_ids'], 'replaced_event_ids', empty=True)
            _check(sorted(seeds) == p['replaced_event_ids'], 'unsorted replaced_event_ids')
            aliases = set()
            removed = 0
            for row in self.refit_events(sid, start, stop):
                key = row['event_id']
                # A rescue can inherit its template from a fixed split or merged neighbor.
                aliases.add((row['unit_idx'], row['template_version_idx']))
                if key in seeds and start <= row['sample_index'] < stop:
                    self.drop(row['component_id'], (key,))
                    removed += 1
            _check(removed == len(seeds), 'replaced event not active in refit window')
        else:
            digest = p['patch_sha256']
            _check(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                   'invalid patch_sha256')
            _check(_number(p['new_residual_l2']) and p['new_residual_l2'] >= 0, 'invalid refit residual')
            patch_cid = p['component_id']
            if patch_cid is not None:
                _check(type(patch_cid) is int, 'invalid component_id')
                self.bundle.component(patch_cid)
            seeds = _id_list(p['replaced_event_ids'], 'replaced_event_ids', empty=True)
            _check(sorted(seeds) == p['replaced_event_ids'], 'unsorted replaced_event_ids')
            aliases = {(self.assignment[k], self.version[k]) for k in self.active}
            for key in p['replaced_event_ids']:
                _check(key in self.active, 'replaced event not active')
                ev_sid = self.segment_ids[key]
                ev_tick = self.active[key].sample_index - data.segments[ev_sid]['source_start_sample']
                cid = next((r['component_id'] for r in self.refit_events(ev_sid, ev_tick, ev_tick + 1)
                            if r['event_id'] == key), -1)
                self.drop(cid, (key,))

        default_cid = -1 if windowed or patch_cid is None else patch_cid

        def verify(row):
            ev_sid = sid if windowed else _integer(row['segment_id'], 'segment_id', len(data.segments))
            seg = data.segments[ev_sid]
            tick = _integer(row['sample_index'], 'sample_index', seg['n_samples'])
            if windowed:
                _check(_integer(row.get('segment_id', sid), 'segment_id') == sid and start <= tick < stop,
                       'refit event outside window')
            _integer(row.get('flags', 0), 'flags', 32)
            raw_cid = row.get('component_id')
            cid = default_cid if raw_cid is None else raw_cid
            _check(type(cid) is int, 'invalid component_id')
            if cid != -1:
                _check(self.bundle.component(cid)['segment_id'] == ev_sid, 'refit component segment mismatch')
            version = self.bundle.versions[_integer(row['template_version_idx'], 'template_version_idx',
                                                    len(self.bundle.versions))]
            unit = self.unit(row['unit_idx'])
            _check(unit == version['unit_idx'] or (unit, row['template_version_idx']) in aliases,
                   'refit unit/template mismatch')
            amp = row['amplitude_rel']
            _check(_number(amp) and amp > 0 and isfinite(amp * version['baseline_amplitude_uv']),
                   'invalid refit amplitude')
            clock = _clock(seg, data.manifest['sampling_rate_hz'])
            sample = tick + seg['source_start_sample']
            time = clock.seconds(sample, row['fractional_offset'])
            return ev_sid, clock, version, sample, time

        high = self.max_event_id
        previous = (-1, -1, -1)
        _check(isinstance(p['new_events'], list), 'expected new_events list')
        for row in p['new_events']:
            _check(isinstance(row, dict) and 'segment_id' in row and row.keys() <= _COLUMNS.keys(),
                   'invalid refit event fields')
            key = _integer(row['event_id'], 'event_id')
            _check(key > high and key not in self.event_ids, 'refit event ID must be fresh')
            ev_sid, clock, version, sample, time = verify(row)
            _check((ev_sid, sample, key) > previous, 'unsorted refit events')
            previous = ev_sid, sample, key
            name = self.register(ev_sid, key)
            event = Event(event_id=name, segment_id=clock.segment_id, clock_id=clock.clock_id,
                          unit_id=version['unit_id'], template_version=version['template_version'],
                          sample_index=sample, fractional_offset=row['fractional_offset'], time_seconds=time,
                          amplitude_rel=row['amplitude_rel'], status='provisional')
            raw_cid = row.get('component_id')
            cid = default_cid if raw_cid is None else raw_cid
            self.activate(row, event, cid)
            seeds.add(key)

        if windowed:
            def candidate(row):
                key = _integer(row['event_id'], 'event_id')
                _, _, _, _, time = verify(row)
                _check(row['status'] in ('assigned', 'provisional') and _number(row['time_seconds'])
                       and abs(time-row['time_seconds']) <= 1e-12, 'invalid refit candidate')
                return key

            # A losing candidate retains its source ID. Winners use the new IDs.
            _validate_trials(p['alternatives'], seeds, candidate)

    def finish(self, notes):
        # Relabel from the original version once, not once per command. Distinct
        # (unit, version) pairs may have the same colon-joined spelling.
        used = set(self.keys.values())
        aliases = {}
        for key, target in self.assignment.items():
            e = self.active[key]
            uid = self.unit_ids[target]
            if uid == e.unit_id or (uid, e.key) in aliases:
                continue
            version = f'origin:{e.unit_id}:{e.template_version}'
            while (uid, version) in used:
                version += f':{self.version[key]}'
            aliases[uid, e.key] = version
            used.add((uid, version))

        def curate(ring, sid):
            bank = {u.key: (u, c) for u, c in zip(ring.units, ring.coefficients, strict=True)}
            segments = {s['source_segment_id']: s['segment_id'] for s in self.bundle.data.segments}

            def identify(e):
                return self.wire[sid if sid is not None else segments[e.segment_id], e.event_id]

            def assigned(key):
                e = self.active[key]
                # The shared bundle bank may span distinct native Rings.
                if e.key not in bank:
                    bank[e.key] = next((u, c) for source in self.fit
                                       for u, c in zip(source.units, source.coefficients, strict=True)
                                       if u.key == e.key)
                uid = self.unit_ids[self.assignment[key]]
                if uid == e.unit_id:
                    return e
                version = aliases[uid, e.key]
                if (uid, version) not in bank:
                    u, c = bank[e.key]
                    bank[uid, version] = replace(u, unit_id=uid, template_version=version), c
                return replace(e, unit_id=uid, template_version=version)

            r = ring.refinement
            original = {identify(e): e for e in r.events}
            events = [assigned(k) for k in original if k in self.active]
            rejected = r.rejected
            if self.changed:
                # Preserve native addition order, including ties outside the edit.
                promoted = sorted(k for k in self.changed if k in self.active and k not in original
                                  and (sid is None or self.segment_ids[k] == sid))
                events.extend(assigned(k) for k in promoted)
                seeds = {identify(e): e for e in ring.seeds}
                rejected = tuple(e for e in rejected if identify(e) not in self.active)
                rejected += tuple(seeds.get(k, e) for k, e in original.items() if k not in self.active)
            return replace(ring, units=tuple(u for u, _ in bank.values()),
                           coefficients=tuple(c for _, c in bank.values()),
                           refinement=replace(r, events=tuple(events), rejected=rejected))

        if isinstance(self.fit, tuple):
            fit = tuple(curate(ring, sid) for sid, ring in enumerate(self.fit))
        else:
            fit = curate(self.fit, None)
        return CuratedFit(fit, self.labels, notes, self.deferred, self.event_ids, self.segment_ids,
                          self.assignment, self.version, self.unit_ids, self.keys, self.receipts)


def _records(path, code):
    with path.open('rb') as f:
        for line, raw in enumerate(f, 1):
            try:
                row = _decode(raw)
                _check(isinstance(row, dict), 'expected JSON object')
            except _BAD_INPUT as exc:
                raise CurationImportError(code, str(exc), line=line) from exc
            yield line, row


def _window_bounds(data, sid, p):
    start = _integer(p['t_start'], 't_start')
    stop = _integer(p['t_stop'], 't_stop')
    _check(start < stop <= data.segments[sid]['n_samples']
           and stop-start <= int(.200 * data.manifest['sampling_rate_hz']), 'invalid refit window')
    return start, stop


def _request(state, row):
    """Resolve the request target against active wire IDs, not source names."""
    data = state.bundle.data
    kind, p = row['kind'], row['payload']
    if kind == 'RequestDeleteEvent':
        key = _integer(p['event_id'], 'event_id')
        _check(key in state.active, 'delete requires an active event')
        sid = state.segment_ids[key]
        tick = state.active[key].sample_index - data.segments[sid]['source_start_sample']
        params = dict(forbidden_event_ids=[key])
    elif kind == 'RequestRescueSpike':
        sid = _integer(p['segment_id'], 'segment_id', len(data.segments))
        tick = _integer(p['sample_index'], 'sample_index', data.segments[sid]['n_samples'])
        hint = p.get('channel_hint')
        if hint is not None:
            _integer(hint, 'channel_hint', data.manifest['n_channels'])
        unit = state.unit(p['target_unit_idx'])
        params = dict(rescue_hints=[dict(sample_index=tick, unit_idx=unit, channel_hint=hint)])
    else:
        component = state.bundle.component(p['component_id'])
        sid = component['segment_id']
        candidates = component['rejected']
        seed_key = 'rejected_seed_id' if 'rejected_seed_id' in p else ('seed_id' if 'seed_id' in p else None)
        if seed_key is not None:
            seed = _integer(p[seed_key], seed_key)
            candidates = [r for r in candidates if r['seed_id'] == seed]
        _check(len(candidates) == 1 and candidates[0]['seed_id'] not in state.active,
               'promotion requires one rejected seed')
        target = candidates[0]
        tick = target['sample_index']
        unit = state.unit(p['target_unit_idx']) if 'target_unit_idx' in p else target['unit_idx']
        promo_ver = target['template_version_idx'] if unit == target['unit_idx'] else None
        params = dict(component_id=p['component_id'], _promotion_version_idx=promo_ver,
                      rescue_hints=[dict(sample_index=tick, unit_idx=unit)])
    if 't_start' in p or 't_stop' in p:
        start, stop = _window_bounds(data, sid, p)
        _check(start <= tick < stop, 'request target outside refit window')
    return sid, tick, params


def _matches_deletion(state, key, tick, patch):
    replaced = patch['replaced_event_ids']
    if key not in replaced:
        return False
    # Refitting allocates fresh IDs even to surviving spikes. A survivor within
    # the one-tick recentering range must be attributable to another source.
    unit, version = state.assignment[key], state.version[key]
    survivors = [e['sample_index'] for e in patch['new_events']
                 if e['unit_idx'] == unit and e['template_version_idx'] == version]
    if not any(abs(sample-tick) <= 1 for sample in survivors):
        return True
    origin = state.active[key].sample_index - tick
    others = sorted(state.active[i].sample_index - origin for i in replaced
                    if i != key and state.assignment[i] == unit and state.version[i] == version)
    # Patch rows are time sorted; consume each possible neighbor at most once.
    pos = 0
    for sample in survivors:
        pos = bisect_left(others, sample-1, pos)
        if pos == len(others) or others[pos] > sample+1:
            return False
        pos += 1
    return True


def _matches(state, request, patch):
    sid, tick, params = _request(state, request)
    p = request['payload']
    if 'segment_id' in patch:
        if sid != patch['segment_id'] or not patch['t_start'] <= tick < patch['t_stop']:
            return False
        if 't_start' in p and (p['t_start'], p['t_stop']) != (patch['t_start'], patch['t_stop']):
            return False
    if 'event_id' in p:
        return _matches_deletion(state, p['event_id'], tick, patch)
    unit = params['rescue_hints'][0]['unit_idx']
    version = params.get('_promotion_version_idx')
    patch_cid = patch.get('component_id')
    # Local optimization can recenter a rescue by one tick.
    return any(e['segment_id'] == sid and e['unit_idx'] == unit and abs(e['sample_index']-tick) <= 1
               and (version is None or e['template_version_idx'] == version)
               and ('component_id' not in p
                    or (e.get('component_id') if e.get('component_id') is not None else patch_cid) in (None, -1, p['component_id']))
               for e in patch['new_events'])


def _refit(state, request, blocks, seq, pending_deletes):
    from .inference.local_refit import refit_window

    data = state.bundle.data
    sid, tick, params = _request(state, request)
    margin = data.templates.shape[1]//2 + 2
    if 't_start' in request['payload']:
        start, stop = request['payload']['t_start'], request['payload']['t_stop']
    else:
        width = min(2*margin+1, int(.200 * data.manifest['sampling_rate_hz']))
        start = max(0, tick-width//2)
        stop = min(start+width, data.segments[sid]['n_samples'])
    current = list(state.refit_events(sid, start, stop))
    if pending_deletes:
        params['pinned_events'] = [e for e in current if e['event_id'] in pending_deletes
                                   and start <= e['sample_index'] < stop]
    window = dict(segment_id=sid, t_start=start, t_stop=stop)
    patch = refit_window(state.bundle, **window, **params, current_events=current,
                         min_next_event_id=state.max_event_id if state.max_event_id >= 0 else None,
                         block_override=None if blocks is None else blocks[sid])
    payload = {**window, **vars(patch)}
    state.patch(payload)
    state.deferred.append(request)
    state.receipts.append(dict(request, seq=seq, kind='ApplyRefitPatch', payload=payload))


def _journal(state, path, allow_deferred_physical, blocks):
    pending = []
    last = -1
    for line, row in _records(path, 'invalid_command'):
        context = dict(line=line, seq=row.get('seq'), kind=row.get('kind'))
        try:
            _envelope(row, last)
            if row['kind'] == 'ApplyRefitPatch':
                pending = [item for item in pending if not _matches(state, item[1], row['payload'])]
                state.patch(row['payload'])
            elif row['class'] == 'physical':
                pending.append((context, row))
            else:
                state.apply(row)
            last = row['seq']
        except CurationImportError:
            raise
        except _BAD_INPUT as exc:
            raise CurationImportError('invalid_command', str(exc), **context) from exc
    if not pending:
        return
    if allow_deferred_physical is not True:
        raise CurationImportError('physical_edit', 'physical command requires a refit patch', **pending[0][0])
    if blocks is not None:
        blocks = (blocks,) if isinstance(blocks, Block) else tuple(blocks)
        _check(len(blocks) == len(state.bundle.data.segments) and all(isinstance(b, Block) for b in blocks),
               'expected one Block per segment')
    # Preserve the wire IDs of later deletion targets across overlapping solves.
    pending_deletes = {row['payload']['event_id'] for _, row in pending
                       if row['kind'] == 'RequestDeleteEvent' and type(row['payload'].get('event_id')) is int}
    for context, request in pending:
        try:
            last = _integer(last+1, 'receipt seq', 1 << 64)
            if request['kind'] == 'RequestDeleteEvent':
                pending_deletes.discard(request['payload']['event_id'])
            _refit(state, request, blocks, last, pending_deletes)
        except _BAD_INPUT as exc:
            raise CurationImportError('invalid_command', str(exc), **context) from exc


def _notes(state, path):
    notes = []
    mirrors = {}
    if path.exists():
        for line, row in _records(path, 'invalid_note'):
            try:
                state.note(row)
                if 'seq' in row:
                    seq = _integer(row['seq'], 'seq', 1 << 64)
                    if seq in mirrors:
                        # JSON metadata distinguishes e.g. true from 1, unlike dict equality.
                        _check(_encode(row) == _encode(mirrors[seq]), 'conflicting note mirror')
                        continue
                    mirror = state.journal_notes.pop(seq, None)
                    if mirror is not None:
                        _check(all(mirror[k] == row[k] for k in _COMMANDS['SetNote']), 'conflicting note mirror')
                        mirrors[seq] = row
                notes.append(row)
            except _BAD_INPUT as exc:
                raise CurationImportError('invalid_note', str(exc), line=line, seq=row.get('seq')) from exc
    notes.extend(state.journal_notes.values())
    return notes


def import_curation(fit, bundle_dir, *, journal_path=None, allow_deferred_physical=False, blocks=None) -> CuratedFit:
    """Validate the original source, then replay strictly increasing uint64 commands.

    Recorded patches replay directly. Opt in to solve remaining requests in
    journal order using native blocks or, by default, bundle voltage. No command
    mutates the input fit or files, even if a later record is invalid.
    """
    root = Path(bundle_dir)
    try:
        bundle = _open_bundle(root)
        state = _Replay(fit, bundle, _bind(fit, bundle))
    except _BAD_INPUT as exc:
        raise CurationImportError('invalid_bundle', str(exc)) from exc
    try:
        path = root/'curation_journal.jsonl' if journal_path is None else Path(journal_path)
        _journal(state, path, allow_deferred_physical, blocks)
        return state.finish(_notes(state, root/'notes.jsonl'))
    except CurationImportError:
        raise
    except _BAD_INPUT as exc:
        raise CurationImportError('invalid_curation', str(exc)) from exc
