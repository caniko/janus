"""Paired injection interventions and post-replay scoring, never imported by the detector."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from reference_audit import FRAMES, RATE, grid
from reference_hybrid import FS, SITES, scale


CACHE = Path('runs/reference-audit-v1')
AUDIT = Path('verification/reference_audit.json')
SEED = 2147311
# Multipliers of the local voltage and its sum at the reference, respectively.
CASES = {'sham': (0, 0), 'local': (1, 0), 'half': (1, .5), 'equal': (1, 1),
         'opposite': (1, -.5), 'reference': (0, 1), 'inverted_reference': (0, -1)}
ARMS = ('raw', 'unit', 'fit', 'shifted')


def pulses(sigma, rng):
    design = list(product(range(3), (4, 6, 8, 12), ('single', 'burst', 'pair')))*3
    rng.shuffle(design)
    voltage = np.zeros((FRAMES, 3))
    events = []
    for i, (origin, level, kind) in enumerate(design):
        at = 2600 + 540*i + int(rng.integers(-150, 151)) + rng.uniform(-.45, .45)
        sites = [(origin, at, 1., kind)]
        if kind == 'burst':
            sites.append((origin, at+60, .55, 'follower'))
        elif kind == 'pair':
            sites.append(((origin+1) % 3, at+3, .55, 'weak_pair'))
        for site, t, gain, role in sites:
            # Invert the filter's 10 ms trim, then place the analytic pulse on the ADC grid.
            q = (t + .010*FS)*RATE/FS
            j = round(q)
            x = (np.arange(j-45, j+46)-q)*1000/RATE
            shape = -1/(1+(x/(.085+.018*site))**2) + .35*np.exp(-.5*((x-.27)/.125)**2)
            voltage[j-45:j+46, site] += gain*level*sigma[site]*shape
            events.append((site, t, role, level))
    return voltage, events


def trials(i, meta, calibration, counts):
    # Hold the pulse schedule and native background fixed across all interventions.
    raw_uv = counts[1:]*np.array(meta['gain_uv']) + np.array(meta['offset_uv'])
    physical = dict(meta, gain_uv=[1.]*4, offset_uv=[0.]*4)
    assignments = []
    windows = np.empty((2*len(CASES), *calibration.shape))
    order = np.random.default_rng([SEED, i, 0]).permutation(len(windows))
    for j, section in enumerate(('near', 'late'), 1):
        signal, events = pulses(scale(calibration), np.random.default_rng([SEED, i, j]))
        total = signal.sum(axis=1)
        for case, (active, leak) in CASES.items():
            mixed = raw_uv[j-1].copy()
            if active:
                mixed[:, 1:] += signal
            if leak:
                mixed[:, 0] += leak*total
            slot = int(order[len(assignments)])
            windows[slot] = grid(mixed, meta['starts'][j], physical)
            assignments.append((section, case, events, slot))
    return windows, assignments


def inputs():
    audit = json.loads(AUDIT.read_bytes())
    for i, (meta, previous) in enumerate(zip(audit['index'], audit['results'], strict=True)):
        x = np.load(CACHE/(meta['asset']+'.npy'), allow_pickle=False)
        if previous['asset'] != meta['asset'] or sha256(x).hexdigest() != meta['counts_sha256']:
            raise ValueError('input does not match the previous audit')
        cal = grid(x[0], meta['starts'][0], meta)
        yield previous, cal, *trials(i, meta, cal, x)


def stage(directory):
    directory.mkdir()
    for i, (_, cal, voltage, _) in enumerate(inputs()):
        with (directory/f'{i:02}.npz').open('xb') as f:
            np.savez(f, calibration=cal, voltage=voltage)


def match(events, trains):
    # Same-site windows are disjoint, so nearest within 0.2 ms is already one-to-one.
    times = [np.asarray(trains[key]) for key in SITES]
    errors = []
    last = [-np.inf]*3
    for site, t, _, _ in events:
        if t-last[site] <= 8:
            raise ValueError('overlapping evaluation windows')
        last[site] = t
        train = times[site]
        left, right = np.searchsorted(train, t-4), np.searchsorted(train, t+4, side='right')
        errors.append(float(min(abs(train[left:right]-t))*1e6/FS) if right > left else None)
    return errors


def score(first, second):
    data = first.read_bytes()
    if data != second.read_bytes():
        raise ValueError('fresh-process replays differ')
    for forecast, (prev, cal, voltage, assignments) in zip(map(json.loads, data.splitlines()), inputs(), strict=True):
        if (forecast['models'] != prev['models'] or forecast['calibration'] != sha256(cal).hexdigest()
                or len(forecast['windows']) != len(assignments)):
            raise ValueError('calibration or model mismatch')
        for section in ('near', 'late'):
            hits, counts, raw = {}, {}, {}
            subset = [a for a in assignments if a[0] == section]
            for _, case, events, slot in subset:
                row = forecast['windows'][slot]
                if row['sha256'] != sha256(voltage[slot]).hexdigest():
                    raise ValueError('staged voltage does not match intervention')
                active = CASES[case][0]
                if row['raw'] != raw.setdefault(active, row['raw']):
                    raise ValueError('reference affected the unreferenced arm')
                hits[case] = {arm: match(events, row[arm]) for arm in ARMS}
                counts[case] = {arm: sum(map(len, row[arm].values())) for arm in ARMS}
            yield dict(asset=prev['asset'], section=section, events=subset[0][2],
                       errors_us=hits, total_proposals=counts)


def aggregate(path):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    audit = json.loads(AUDIT.read_bytes())
    windows = [(r, s) for r in audit['results'] for s in ('near', 'late')]
    energy, roles, levels, sites = [], [], [], []
    for (prev, section), row in zip(windows, rows, strict=True):
        if (row['asset'], row['section']) != (prev['asset'], section):
            raise ValueError('missing or reordered measurements')
        for site, _, role, level in row['events']:
            energy.append(prev[section]['fit'][site])
            sites.append(SITES[site])
            roles.append(role)
            levels.append(level)
    lower = np.array(energy) < 1.
    groups = {'all': np.ones(len(energy), bool), 'lower_energy': lower, 'other': ~lower}
    for axis in (roles, levels, sites):
        for key in sorted(set(axis)):
            groups[str(key)] = np.array(axis) == key
    result = {}
    for arm in ARMS:
        errors = {case: np.array([e for row in rows for e in row['errors_us'][case][arm]], float)
                  for case in CASES}
        hit = {case: np.isfinite(t) for case, t in errors.items()}
        summary = {}
        for case, mask in hit.items():
            timing = errors[case][mask]
            summary[case] = dict(
                hits={k: int((mask & g).sum()) for k, g in groups.items()},
                appeared=int((mask & ~hit['sham']).sum()), disappeared=int((~mask & hit['sham']).sum()),
                median_us=float(np.median(timing)) if len(timing) else None,
                proposals=sum(row['total_proposals'][case][arm] for row in rows))
        result[arm] = summary
    return dict(opportunities={k: int(g.sum()) for k, g in groups.items()}, arms=result)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(Path(sys.argv[2]))
    elif sys.argv[1] == 'score':
        for row in score(*map(Path, sys.argv[2:])):
            print(json.dumps(row, sort_keys=True, allow_nan=False))
    elif sys.argv[1] == 'aggregate':
        print(json.dumps(aggregate(Path(sys.argv[2])), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage directory | score first.jsonl second.jsonl | aggregate scores.jsonl')
