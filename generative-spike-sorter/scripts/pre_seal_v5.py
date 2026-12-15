"""Opened ADR-29 panel only. Run with the single-thread environment in gensort.inference.

predict V3 V4 KEY FILE: emit voltage-only events in a fresh process, twice
into separate files KEY-1.json and KEY-2.json. panel V3 V4 REFS DIRECTORY
checks both files before loading any opened reference. V3, V4 and REFS are
as in autopsy_v4.py; REFS is required. No remote reference fallback.
"""
import argparse
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import torch

import autopsy_v4 as audit
from gensort.inference.wideband import production


COMPARATORS = ('mountainsort5', 'lupin')


def predict(v3, v4, key, output):
    if key not in audit.PANEL:
        raise ValueError('not an opened recording')
    block, _ = audit.voltage(key, v3, v4)
    digest = sha256(block.raw).hexdigest()
    fit = production(block)
    bank = {u.key for u in fit.units}
    audit.check(len(bank), len(fit.units), 'unique versions')
    events = fit.refinement.events
    audit.check(len({e.event_id for e in events}), len(events), 'unique events')
    if any(e.key not in bank for e in events):
        raise ValueError('unknown template')
    with output.open('x') as out:
        json.dump(dict(voltage=digest, events=[asdict(e) for e in events]), out,
                  sort_keys=True, allow_nan=False, separators=(',', ':'))


def f1(row):
    return Fraction(2*row['tp'], row['reference']+row['mapped_events'])


def summarize(cells):
    def pool(keys):
        sums = {}
        for arm in (audit.CURRENT, 'production', *COMPARATORS):
            rows = [cells[k]['scores'][arm] for k in keys]
            totals = {field: sum(row[field] for row in rows) for field in ('tp', 'reference', 'mapped_events')}
            sums[arm] = dict(**totals, f1=str(f1(totals)), mean=str(sum(map(f1, rows))/len(keys)))
        return dict(cells=keys, scores=sums, passed={arm: f1(sums['production']) >= f1(sums[arm])
                                                  for arm in COMPARATORS})
    identifiable, catastrophic = [], []
    for key, cell in cells.items():
        rows = cell['scores']
        best = max(f1(rows[arm]) for arm in COMPARATORS)
        if best >= Fraction(1, 2) or cell['peak_sd'] >= 8:
            identifiable.append(key)
        if best >= Fraction(1, 2) and best-f1(rows['production']) >= Fraction(1, 5):
            catastrophic.append(key)
    if not identifiable:
        raise ValueError('empty identifiable tier')
    all_cells, tier = pool(list(cells)), pool(identifiable)
    mean_pass = Fraction(tier['scores']['production']['mean']) >= Fraction(3, 4)
    return dict(all=all_cells, identifiable=tier, catastrophic=catastrophic, mean_pass=mean_pass,
                passed=mean_pass and not catastrophic and all(all(s['passed'].values()) for s in (all_cells, tier)))


def panel(v3, v4, refs, directory):
    replays = {}
    for key in audit.PANEL:
        first, second = [(directory/f'{key}-{i}.json').read_bytes() for i in (1, 2)]
        if first != second:
            raise ValueError(f'{key}: nonidentical replays')
        replays[key] = first
    baseline = audit.load(Path('verification/forensic_autopsy_v4.json'))['cells']
    cells = {}
    for key, data in replays.items():
        before = baseline[key]
        replay = json.loads(data)
        audit.check(replay['voltage'], before['voltage_sha256'], key)
        ref = audit.reference(key, v3, v4, refs)
        audit.check(sha256(ref).hexdigest(), before['reference_sha256'], key)
        trains = {}
        for event in replay['events']:
            trains.setdefault(event['unit_id'], []).append(event['sample_index']+event['fractional_offset'])
        scores = {name: before['scores'][name] for name in (audit.CURRENT, *COMPARATORS)}
        scores['production'] = audit.score(ref, trains)[0]
        cells[key] = dict(peak_sd=before['peak_sd'], voltage_sha256=replay['voltage'],
                          reference_sha256=before['reference_sha256'], both_replays_sha256=sha256(data).hexdigest(),
                          scores=scores)
    return dict(cells=cells, pooled=summarize(cells),
                metric='ADR-29, opened 30 s, 15 kHz [150,449850), 3 ticks; 7.5 ticks diagnostic only',
                baseline='verification/forensic_autopsy_v4.json', replays=2)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('predict', 'panel'))
    parser.add_argument('v3', type=Path)
    parser.add_argument('v4', type=Path)
    parser.add_argument('key_or_refs')
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.action == 'predict':
        predict(args.v3, args.v4, args.key_or_refs, args.path)
    else:
        print(json.dumps(panel(args.v3, args.v4, Path(args.key_or_refs), args.path), indent=2, allow_nan=False))
