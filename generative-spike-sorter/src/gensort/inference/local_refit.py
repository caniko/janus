"""Bounded janus-refit/v1 edits on a frozen measured-voltage template bank."""
from bisect import bisect_left
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import floor, isfinite
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from .. import bundle
from ..bundle import _check, _integer
from ..contracts import Block, Clock, canonical
from ..model import render
from .refine import _components, _hypotheses, _position


@dataclass(frozen=True)
class RefitPatch:
    refit_id: str
    replaced_event_ids: list[int]
    new_events: list[dict]
    alternatives: list[dict]
    residual_l2_before: float
    residual_l2_after: float
    patch_sha256: str


def configure_threads():
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    torch.set_num_threads(1)


def patch_digest(segment_id, t_start, t_stop, patch: dict) -> str:
    payload = dict(segment_id=segment_id, t_start=t_start, t_stop=t_stop)
    for key in ('replaced_event_ids', 'new_events', 'alternatives', 'residual_l2_before', 'residual_l2_after'):
        _check(key in patch, f'missing patch field: {key}')
        payload[key] = patch[key]
    return sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class _Window:
    clock: Clock
    origin: int  # source clock index of segment-local tick zero
    left: int
    voltage: np.ndarray
    templates: np.ndarray  # cubic coefficients in µV at amplitude_rel=1
    owners: list[int]
    events: list[dict]
    max_event_id: int
    n_components: int

    def residual(self, events):
        ordered = sorted(events, key=lambda e: (e['sample_index'], e['event_id']))
        columns = {k: [e[k] for e in ordered] for k in
                   ('sample_index', 'fractional_offset', 'amplitude_rel', 'template_version_idx')}
        return self.voltage - bundle._prediction(self.templates, columns, self.left, self.left+len(self.voltage))


def _bounds(start, stop, n, rate, k):
    _integer(start, 't_start')
    _integer(stop, 't_stop')
    _check(start < stop <= n, f'expected 0 <= t_start < t_stop <= {n}')
    _check(rate is not None, 'refit requires a regular sampling rate')
    _check(stop-start <= floor(.200*rate), 'refit window exceeds 200 ms')
    # Same cubic support as model.render and bundle._prediction.
    margin = k//2+2
    return max(0, start-margin), min(n, stop+margin)


def _voltage(block, left, right):
    sl = slice(left, right)
    _check(block.operator_id == 'measured_uv' and block.valid[sl].all(), 'expected valid measured voltage')
    return replace(block, start=block.start+left, raw=block.raw[sl], valid=block.valid[sl]).voltage()


def _from_bundle(source, sid, start, stop, override, use_disk_events):
    data = source.data
    s = data.segments[_integer(sid, 'segment_id', len(data.segments))]
    m = data.manifest
    clock = bundle._clock(s, m['sampling_rate_hz'])
    origin = s['source_start_sample']
    _, k, d = data.templates.shape
    left, right = _bounds(start, stop, s['n_samples'], clock.rate_hz, k)
    if override is None:
        voltage = np.memmap(data.root/s['path'], mode='r', dtype='<f4', offset=left*d*4, shape=(right-left, d))
    else:
        _check(isinstance(override, Block) and override.clock == clock and override.start == origin
               and len(override.raw) == s['n_samples'] and override.channel_ids == tuple(m['channel_ids'])
               and override.group_ids == tuple(m['channel_groups']), 'block_override disagrees with segment')
        voltage = _voltage(override, left, right)
    events = []
    if use_disk_events:
        a = data.events
        lo = bisect_left(a['segment_id'], sid)
        hi = bisect_left(a['segment_id'], sid+1, lo)
        half = k//2+2
        begin = bisect_left(a['sample_index'], left-half, lo, hi)
        end = bisect_left(a['sample_index'], right+half, begin, hi)
        events = [{name: column[i].item() for name, column in a.items()} for i in range(begin, end)]
    return _Window(clock, origin, left, voltage, data.templates, [v['unit_idx'] for v in source.versions],
                   events, len(source.sources)-1, len(source.index))


def _from_native(block, fit, sid, start, stop, use_native_events):
    _check(isinstance(block, Block) and all(hasattr(fit, k) for k in ('units', 'coefficients', 'refinement')),
           'expected a native Block and fit or a bundle')
    r = fit.refinement
    trace = getattr(r, 'trace', ())
    k = len(fit.coefficients[0]) if len(fit.coefficients) else 0
    left, right = _bounds(start, stop, len(block.raw), block.clock.rate_hz, k)
    voltage = _voltage(block, left, right)
    templates = np.empty((len(fit.units), k, len(block.channel_ids)))
    units, versions, owners = {}, {}, []
    for i, (unit, c) in enumerate(zip(fit.units, fit.coefficients, strict=True)):
        _check(unit.key not in versions and unit.support_channel_ids == block.channel_ids
               and c.shape == templates.shape[1:] and k >= 3 and k % 2, 'invalid native template bank')
        versions[unit.key] = i
        owners.append(units.setdefault(unit.unit_id, len(units)))
        np.multiply(c, unit.baseline_amplitude_uv, out=templates[i])
    # Match bundle._project_segment: first occurrence in active, rejected, then seeds.
    numbers = {}
    for table in (r.events, getattr(r, 'rejected', ()), getattr(fit, 'seeds', ())):
        for e in table:
            numbers.setdefault(e.event_id, len(numbers))
    events = []
    if use_native_events:
        membership = {key: i for i, row in enumerate(trace) for key in row['ids']}
        half = k//2+2
        for e in r.events:
            t = e.sample_index-block.start
            if left-half <= t < right+half:
                _check(e.key in versions, 'event outside template bank')
                v = versions[e.key]
                e.validate(block.clock, fit.units[v])
                events.append(dict(event_id=numbers[e.event_id], segment_id=sid, sample_index=t,
                                   fractional_offset=e.fractional_offset, amplitude_rel=e.amplitude_rel,
                                   unit_idx=owners[v], template_version_idx=v, component_id=membership.get(e.event_id, -1)))
    return _Window(block.clock, block.start, left, voltage, templates, owners, events, len(numbers)-1, len(trace))


def _sequence(value, name):
    _check(isinstance(value, (tuple, list)), f'expected {name} list')
    return value


def _ids(value, name):
    result = {_integer(i, name) for i in _sequence(value, name)}
    _check(len(result) == len(value), f'duplicate {name}')
    return result


def _active(window, current, sid, n, source=None, component_id=None):
    if current is None:
        return {e['event_id']: e for e in window.events}
    active = {}
    # The bundle filter was already checked; read each remaining component at most once.
    checked = {-1, component_id}
    for e in _sequence(current, 'current_events'):
        _check(isinstance(e, dict), 'expected current event object')
        key = _integer(e.get('event_id'), 'event_id')
        _check(key not in active, 'duplicate current event_id')
        _check(_integer(e.get('segment_id'), 'segment_id') == sid, 'wrong current event segment_id')
        # Replay may have merged or split a unit without changing its physical template.
        _integer(e.get('unit_idx'), 'unit_idx', 1 << 31)
        _integer(e.get('template_version_idx'), 'template_version_idx', len(window.templates))
        tick = _integer(e.get('sample_index'), 'sample_index', n)
        cid = e.get('component_id', -1)
        _check(type(cid) is int and -1 <= cid < window.n_components, 'invalid component_id')
        if source is not None and cid not in checked:
            _check(source.component(cid)['segment_id'] == sid, 'current component_id belongs to another segment')
            checked.add(cid)
        amp, frac = e.get('amplitude_rel'), e.get('fractional_offset')
        _check(bundle._number(amp) and amp > 0 and bundle._number(frac) and -.5 <= frac < .5,
               'invalid current amplitude_rel or fractional_offset')
        window.clock.seconds(tick+window.origin, frac)
        active[key] = e
    return active


@dataclass(frozen=True)
class _Candidate:
    event_id: int
    sample_index: int
    fractional_offset: float
    amplitude_rel: float
    unit_idx: int
    template_version_idx: int
    component_id: int
    source_id: int | None

    @property
    def key(self):
        return self.unit_idx, self.template_version_idx


def _candidates(window, active, start, stop, pinned, forbidden, hints, units, cid, floor_id, promotion_version_idx):
    known = set(window.owners) | {e['unit_idx'] for e in active.values()}
    allowed = known if units is None else _ids(units, 'active_unit_ids')
    _check(allowed <= known, 'unknown active unit_idx')
    if cid is not None:
        _integer(cid, 'component_id', window.n_components)
    scoped = {i: e for i, e in active.items() if start <= e['sample_index'] < stop
              and (cid is None or e.get('component_id', -1) == cid)}
    fixed = set()
    for pin in _sequence(pinned, 'pinned_events'):
        _check(isinstance(pin, dict), 'expected pinned event object')
        key = _integer(pin.get('event_id'), 'pinned event_id')
        unit = _integer(pin.get('unit_idx'), 'pinned unit_idx')
        _check(key in active and key not in fixed and active[key]['unit_idx'] == unit, 'invalid pinned event')
        fixed.add(key)
    banned = _ids(forbidden, 'forbidden_event_ids')
    _check(not fixed & banned, 'pinned event cannot be forbidden')
    _check(banned <= scoped.keys(), 'forbidden event outside refit scope')
    replaced = sorted(i for i, e in scoped.items() if i in banned or (i not in fixed and e['unit_idx'] in allowed))
    last = max(window.max_event_id, max(active, default=-1))
    if floor_id is not None:
        last = max(last, _integer(floor_id, 'min_next_event_id'))
    candidates = []

    def add(t, frac, amp, unit, version, component, source_id):
        key = _integer(last+len(candidates)+1, 'new event_id')
        candidates.append(_Candidate(key, t, frac, amp, unit, version, component, source_id))

    for key in replaced:
        if key not in banned:
            e = active[key]
            add(e['sample_index'], e['fractional_offset'], e['amplitude_rel'], e['unit_idx'],
                e['template_version_idx'], e.get('component_id', -1), key)
    seen = set()
    hints = _sequence(hints, 'rescue_hints')
    if promotion_version_idx is not None:
        _check(len(hints) == 1, 'promotion requires one rescue hint')
    for hint in hints:
        _check(isinstance(hint, dict), 'expected rescue hint object')
        t = _integer(hint.get('sample_index'), 'rescue sample_index')
        unit = _integer(hint.get('unit_idx'), 'rescue unit_idx')
        _check(start <= t < stop, 'rescue hint outside [t_start,t_stop)')
        _check(unit in allowed, 'unknown or inactive rescue unit_idx')
        channel = hint.get('channel_hint')
        if channel is not None:
            _integer(channel, 'channel_hint', window.templates.shape[2])
        _check((unit, t) not in seen, 'duplicate rescue hint')
        seen.add((unit, t))
        hint_version = hint.get('template_version_idx')
        if promotion_version_idx is not None:
            version = _integer(promotion_version_idx, 'template_version_idx', len(window.owners))
            _check(window.owners[version] == unit, 'promotion template belongs to another unit')
        elif hint_version is not None:
            version = _integer(hint_version, 'template_version_idx', len(window.owners))
            _check(window.owners[version] == unit, 'rescue template belongs to another unit')
        else:
            versions = [i for i, owner in enumerate(window.owners) if owner == unit]
            if not versions:
                versions = sorted({e['template_version_idx'] for e in active.values() if e['unit_idx'] == unit})
            version = versions[0] if channel is None else max(
                versions, key=lambda v: np.abs(window.templates[v, :, channel]).max())
        add(t, 0., 1., unit, version, -1 if cid is None else cid, None)
    return replaced, candidates


def _solve(group, window, target, start, stop):
    """Use refine's bounded subset beam, conditioning every trial on required rescues.

    The bundle has no fitted noise model. Score the observed µV residual directly;
    render on full support but never score invented samples beyond a segment edge.
    """
    radius = window.templates.shape[1]//2 + 3
    left = max(window.left, group[0].sample_index-radius)
    right = min(window.left+len(target), group[-1].sample_index+radius+1)
    observed = torch.from_numpy(target[left-window.left:right-window.left])
    clock = Clock(window.clock.segment_id, window.clock.clock_id, right-left+2*radius, 0., window.clock.rate_hz)
    required = [e for e in group if e.source_id is None]
    optional = [e for e in group if e.source_id is not None]
    subsets = _hypotheses(len(optional), 16) if optional else [()]
    trials = []
    for subset in subsets:
        seeds = required + [optional[i] for i in subset]
        if not seeds:
            trials.append(dict(ids=[], events=[], score=float(.5*observed.square().sum()), status='null'))
            continue
        coeff = torch.from_numpy(np.stack([window.templates[e.template_version_idx] for e in seeds], dtype=np.float64))
        base = torch.ones(len(seeds), dtype=torch.float64)
        x0 = np.array([[_position(e)-left+radius, e.amplitude_rel] for e in seeds], dtype=np.float64).ravel()
        bounds = []
        lo = max(start-.5, -window.origin)-left+radius
        hi = np.nextafter(stop-left+radius-.5, -np.inf)
        for t in x0[::2]:
            bounds.extend(((max(lo, t-1), min(hi, t+1)), (.25, 4.)))

        def evaluate(x):
            z = torch.tensor(x, requires_grad=True)
            centers = torch.floor(z[::2]+.5).long()
            wave = render(clock, centers, z[::2]-centers, z[1::2], base, coeff)
            loss = .5*(observed-wave[radius:-radius]).square().sum()
            return loss.item(), torch.autograd.grad(loss, z)[0].numpy()

        x0[1::2] = np.clip(x0[1::2], .25, 4.)
        score, _ = evaluate(x0)
        result = minimize(evaluate, x0, method='L-BFGS-B', jac=True, bounds=bounds,
                          options={'maxiter': 32, 'maxls': 12, 'ftol': 1e-12})
        status = 'rollback_to_seed'
        if isfinite(result.fun) and result.fun < score:
            x0, score = result.x, float(result.fun)
            status = 'converged' if result.success else 'budget_or_failed_search'
        events = []
        for e, (position, amp) in zip(seeds, x0.reshape(-1, 2)):
            index, offset = canonical(float(position))
            events.append(replace(e, sample_index=index+left-radius, fractional_offset=offset, amplitude_rel=float(amp)))
        trials.append(dict(ids=[e.event_id for e in events], events=events, score=score, status=status))
    winner = min(trials, key=lambda trial: trial['score'])
    row = dict(ids=[e.event_id for e in group], alternatives=trials, selected=winner['ids'], after=winner['score'])
    return row, winner['events']


def _fields(e):
    return dict(event_id=e.event_id, unit_idx=e.unit_idx, template_version_idx=e.template_version_idx,
                sample_index=e.sample_index, fractional_offset=e.fractional_offset, amplitude_rel=e.amplitude_rel)


def _alternatives(window, group, row, winners):
    # A rejected proposal is still an existing source, not a newly activated ID.
    selected = {e.event_id: e for e in winners}
    wire = {e.event_id: e.event_id if e.event_id in selected else e.source_id for e in group}

    def fields(e):
        return dict(_fields(e), event_id=wire[e.event_id], status='provisional',
                    time_seconds=window.clock.seconds(e.sample_index+window.origin, e.fractional_offset))

    trials, _ = bundle._trials(row, selected, wire.__getitem__, fields)
    return trials


def refit_window(block, fit=None, *, t_start, t_stop, pinned_events=(), forbidden_event_ids=(), rescue_hints=(),
                 active_unit_ids=None, segment_id=0, current_events=None, min_next_event_id=None, component_id=None,
                 block_override=None, _promotion_version_idx=None) -> RefitPatch:
    """Return a deterministic patch, never mutating the fit, bundle or caller's active state."""
    configure_threads()
    sid = _integer(segment_id, 'segment_id', 1 << 32)
    if isinstance(block, (str, Path)):
        try:
            block = bundle._open_bundle(Path(block))
        except bundle._BAD_INPUT as exc:
            raise ValueError(f'invalid bundle: {exc}') from exc
    if isinstance(block, bundle._Bundle):
        _check(fit is None, 'omit fit for bundle refit')
        n = block.data.segments[_integer(sid, 'segment_id', len(block.data.segments))]['n_samples']
        if component_id is not None:
            _check(block.component(component_id)['segment_id'] == sid, 'component_id belongs to another segment')
        window = _from_bundle(block, sid, t_start, t_stop, block_override, current_events is None)
        active = _active(window, current_events, sid, n, block, component_id)
    else:
        _check(block_override is None, 'block_override requires a bundle')
        window = _from_native(block, fit, sid, t_start, t_stop, current_events is None)
        active = _active(window, current_events, sid, len(block.raw))
    replaced, candidates = _candidates(window, active, t_start, t_stop, pinned_events, forbidden_event_ids,
                                      rescue_hints, active_unit_ids, component_id, min_next_event_id,
                                      _promotion_version_idx)
    target = window.residual(active.values())
    before = float(np.linalg.norm(target))
    for key in replaced:
        del active[key]
    if replaced:
        target = window.residual(active.values())
    new, alternatives = [], []
    for group in _components(candidates, window.templates.shape[1]//2+3):
        row, winners = _solve(group, window, target, t_start, t_stop)
        new.extend(dict(_fields(e), segment_id=sid, component_id=e.component_id) for e in winners)
        for trial in _alternatives(window, group, row, winners):
            trial['alt_idx'] = len(alternatives)
            alternatives.append(trial)
    new.sort(key=lambda e: (e['sample_index'], e['event_id']))
    residual = window.residual([*active.values(), *new]) if new else target
    after = float(np.linalg.norm(residual))
    _check(isfinite(before) and isfinite(after), 'nonfinite residual norm')
    patch = dict(replaced_event_ids=replaced, new_events=new, alternatives=alternatives,
                 residual_l2_before=before, residual_l2_after=after)
    digest = patch_digest(sid, t_start, t_stop, patch)
    return RefitPatch(refit_id='refit-'+digest, patch_sha256=digest, **patch)
