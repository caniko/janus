"""Opened paired recordings only. Compare frozen fits, not alternative truth mappings."""
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.signal import find_peaks

import bio_diagnosis as bio
from collision_audit import trains
from gensort.inference.footprint import _windows, split_footprints
from gensort.inference.transfer import _innovations, projection
from gensort.inference.wideband import production
from paired_recall import distance, pooled, reference, voltage
from paired_v3 import SEALS, evaluate


OPENED = (*bio.OPENED, 'm15', 'm52', 'boyden419')


def block_for(root, key):
    if key in bio.OPENED:
        return bio.voltage(key)
    return voltage(root, key, json.loads(SEALS.read_bytes())['sessions'][key])


def truth(key, block):
    return bio.reference(key, block) if key in bio.OPENED else reference(key, block)[0]


def archive(key):
    if key in bio.OPENED:
        return json.loads(Path('verification/production_precision_v3.json').read_bytes())['opened'][key]['scores']
    rows = json.loads(Path('verification/sealed_paired_v3.json').read_bytes())['sealed'][key]['scores']
    return {name: row['cells']['1'] for name, row in rows.items()}


def score(ref, series):
    row = evaluate({'1': ref}, dict(rate=15000., trains=series, diagnostics={}))['cells']['1']
    row['any_train'] = int(np.sum(pooled(ref, series) <= 3))
    return row


def stages(block, fit):
    """Undo identity-only edits by event ID, then replay spatial stratification alone."""
    seeds = {e.event_id: e for e in fit.seeds}
    events = tuple(replace(e, unit_id=seeds[e.event_id].unit_id,
                           template_version=seeds[e.event_id].template_version) for e in fit.refinement.events)
    original = {u.unit_id for r in fit.discoveries for u in r.units}
    bank = [(u, c) for u, c in zip(fit.units, fit.coefficients, strict=True) if u.unit_id in original]
    units = [u for u, _ in bank]
    coefficients = [c for _, c in bank]
    discovery = [replace(r, diagnostics=[]) for r in fit.discoveries]
    spatial = split_footprints(block, discovery, units, coefficients, replace(fit.refinement, events=events))
    return dict(cluster=trains(e for r in fit.discoveries for e in r.events),
                seeds=trains(fit.seeds), parent=trains(events), spatial=trains(spatial.events),
                production=trains(fit.refinement.events))


def attribution(ref, series, scores, origins):
    final = series['production']
    mapped = scores['production']['mapping']
    parent = mapped.split(':spatial:')[0].split(':waveform:')[0]
    spatial = mapped.split(':waveform:')[0]
    left = distance(ref, final[mapped]) > 3
    out = {}
    for key, data in [('same_spatial', {spatial:series['spatial'].get(spatial, [])}),
                      ('other_spatial', {parent:series['parent'].get(parent, [])}),
                      ('other_cluster_same_group', {k:v for k,v in series['parent'].items()
                                                    if origins[k] == origins[parent]}),
                      ('different_group', series['parent'])]:
        hits = pooled(ref, data) <= 3
        out[key] = int(np.sum(left & hits))
        left &= ~hits
    out['no_output'] = int(left.sum())
    hits = np.stack([distance(ref, t) <= 3 for t in final.values()])
    groups = defaultdict(list)
    for k, t in series['parent'].items():
        groups[origins[k]].extend(t)
    multi = np.stack([distance(ref, t) <= 3 for t in groups.values()])
    return dict(misses=out, matching_trains=int(hits.any(axis=1).sum()),
                simultaneous_trains=int(np.sum(hits.sum(axis=0) > 1)),
                simultaneous_groups=int(np.sum(multi.sum(axis=0) > 1)))


def second_pass(block, fit):
    """Diagnostic proposals only. No truth, history or alteration of the 7 SD bank."""
    series = trains(fit.refinement.events)
    if not series:
        return {}, {}
    y = block.voltage()
    y -= np.median(y, axis=0)
    white = _innovations(y, block, fit.noise)
    occupied = np.array([e.sample_index+e.fractional_offset-block.start for e in fit.refinement.events])
    radius = round(.00053*block.clock.rate_hz)
    offsets = np.arange(-radius, radius+1)
    proposals = []
    for key, times in series.items():
        if len(times) < 10:
            continue
        ticks = np.asarray(times)-block.start
        windows = _windows(block, ticks, radius)
        template = np.median(windows, axis=0)
        norm = np.linalg.norm(template)
        if not norm:
            continue
        # Learn the matched filter directly in innovation coordinates.
        wave = np.median(white[np.rint(ticks).astype(int)[:, None]+offsets], axis=0)
        energy = np.linalg.norm(wave)
        if not energy:
            continue
        scores = projection(white, wave/energy, 'reference')
        sd = np.median(abs(scores-np.median(scores)))/.67448975
        peaks, _ = find_peaks(scores, height=(max(5*sd, .25*energy), 1.5*energy), distance=3)
        peaks = peaks[(peaks > radius+8) & (peaks < len(y)-radius-1)]
        peaks = peaks[distance(peaks, occupied) > .0005*block.clock.rate_hz]
        if not len(peaks):
            continue
        x = _windows(block, peaks, radius).reshape(len(peaks), -1)
        cosine = (x @ template.ravel()) / np.maximum(norm*np.linalg.norm(x, axis=1), 1e-30)
        keep = (cosine >= .65) & (distance(peaks, ticks) > .001*block.clock.rate_hz)
        proposals.extend((-float(c), int(t), key) for t, c in zip(peaks[keep], cosine[keep], strict=True))
    added = defaultdict(list)
    taken = set()
    for _, t, key in sorted(proposals):
        if t not in taken:
            added[key].append(t+block.start)
            taken.update(range(t-15, t+16))
    return {k: sorted(v+added.get(k, [])) for k,v in series.items()}, dict(added)


def analyze(key, b, fit, ref, lupin):
    if np.min(np.diff(ref)) <= 6:
        raise ValueError('overlapping strict windows')
    series = stages(b, fit)
    series['template'], added = second_pass(b, fit)
    series['lupin'] = lupin
    scores = {k:score(ref, v) for k,v in series.items()}
    records = archive(key)
    for k, old in [('spatial','baseline_570a730'), ('production','production'), ('lupin','lupin')]:
        if any(records[old][m] != scores[k][m] for m in ('tp','mapped_events','fn')):
            raise ValueError(f'{key} {k} does not reproduce v3')
    origins = {u.unit_id:i for i,r in enumerate(fit.discoveries) for u in r.units}
    hits = {k:pooled(ref, v)<=3 for k,v in series.items()}
    missing = hits['lupin'] & ~hits['production']
    previous = scores['spatial']['mapping']
    lost = (distance(ref, series['spatial'][previous]) <= 3) & (
        distance(ref, series['production'][scores['production']['mapping']]) > 3)
    children = {k:v for k,v in series['production'].items() if k.startswith(previous+':waveform:')}
    return dict(voltage=sha256(b.raw).hexdigest(), reference_sha256=sha256(ref).hexdigest(),
                scores=scores, **attribution(ref, series, scores, origins),
                lost_from_spatial=int(lost.sum()),
                lost_in_children=int(np.sum(lost & (pooled(ref, children) <= 3))),
                lupin_only_any=int(missing.sum()), without_seed=int((missing & ~hits['seeds']).sum()),
                added_calls=sum(map(len, added.values())),
                added_coverage=int(np.sum(hits['template'] & ~hits['production'])))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root, key = sys.argv[1:]
    if key not in OPENED:
        raise ValueError('not an opened recording')
    block = block_for(Path(root), key)
    fit = production(block)
    from benchmark_cpu import lupin
    other = lupin(block)
    print(json.dumps(analyze(key, block, fit, truth(key, block), other), allow_nan=False))
