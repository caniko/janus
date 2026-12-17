"""Opened ADR-32 only. Run predict DIR twice (fresh directories), then
score FIRST SECOND CONTROLS, where CONTROLS is pre_seal_controls.py stdout.
No staging or remote reference fallback. The full exit check is check_adr32.py.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

import autopsy_v5 as opened
from check_adr32 import LOCAL, compare
from gensort import bundle
from kiasort_handoff.ingest_kiasort import REFERENCES


def predict(directory, exports):
    solver = opened.old.paired_v3.git('rev-parse', 'HEAD').decode().strip()
    opened.old.paired_v3.verify_solver(solver)
    directory.mkdir()
    for key in opened.MANIFEST:
        block, xyz = opened.voltage(key)
        voltage = sha256(block.raw).hexdigest()
        fit = opened.wb.production(block)
        opened.old.check(sha256(block.raw).hexdigest(), voltage, key)
        events = fit.refinement.events
        bank = {u.key for u in fit.units}
        if (len(bank) != len(fit.units) or len({e.event_id for e in events}) != len(events)
                or any(e.key not in bank for e in events)):
            raise ValueError(f'{key}: nonunique event or invalid template bank')
        row = dict(solver=solver, voltage_sha256=voltage, fit_sha256=bundle._fit_digest([fit]),
                   trains=opened.old.trains(events))
        with (directory/f'{key}.json').open('x') as out:
            json.dump(row, out, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if key in exports:
            meta = dict(recording=key, revision=solver, block_start=block.start)
            if np.isfinite(xyz).all():
                meta['channel_positions_um'] = xyz
            bundle.export_bundle(fit, block, directory/key, metadata=meta)
    opened.old.paired_v3.verify_solver(solver)


def verified(first, second):
    rows = {}
    for key in opened.MANIFEST:
        a, b = first/f'{key}.json', second/f'{key}.json'
        data = a.read_bytes()
        if a.samefile(b) or data != b.read_bytes():
            raise ValueError(f'{key}: need separate byte-identical predictions')
        rows[key] = dict(json.loads(data), both_replays_sha256=sha256(data).hexdigest())
    solver, = {r['solver'] for r in rows.values()}
    opened.old.paired_v3.verify_solver(solver)
    return solver, rows


def comparators(key, voltage):
    # Re-score the actual archived seeded predictions, not rounded scores.
    if key in opened.PRIOR:
        row = opened.old.load(opened.V5/'opened'/f'{key}.json')
        opened.old.check(row['asset_id'], opened.MANIFEST[key]['asset_id'], key)
        opened.old.check(row['voltage_sha256'], voltage, key)
        return row['trains']
    trains = {}
    for arm in LOCAL[1:]:
        a, b = [opened.V5/'sealed'/f'{key}-{arm}-{run}.json' for run in (1, 2)]
        data = a.read_bytes()
        if a.samefile(b) or data != b.read_bytes():
            raise ValueError(f'{key}/{arm}: comparator replay mismatch')
        row = json.loads(data)
        opened.old.check(row['input']['voltage_sha256'], voltage, key)
        trains[arm] = row['trains']
    return trains


def score(first, second, controls):
    # Finish the entire panel barrier before the first reference load.
    solver, rows = verified(first, second)
    baseline = opened.old.load('verification/ownership_v6.json')['cells']
    cells = {}
    for key, row in rows.items():
        before = baseline[key]
        trains = comparators(key, row['voltage_sha256'])
        opened.old.check(set(trains), set(LOCAL[1:]), key)
        for arm, series in trains.items():
            opened.old.check(opened.old.digest(series), before['scores'][arm]['sha256'], (key, arm))
        trains['production'] = row.pop('trains')
        ref = opened.reference(key)
        scores = {arm: opened.metrics(ref, trains[arm]) for arm in LOCAL}
        best = max(Fraction(scores[a]['f1']) for a in LOCAL[1:])
        production = scores['production']
        margin = Fraction(production['f1']) - best
        production.update(margin=str(margin), within_three=margin >= -Fraction(3, 100),
                          catastrophe=best >= Fraction(1, 2) and margin <= -Fraction(1, 5))
        identifiable = before['peak_sd'] >= 8 or best >= Fraction(1, 2)
        opened.old.check(identifiable, before['identifiable'], key)
        row.pop('solver')
        cells[key] = dict(**row, reference_sha256=sha256(ref).hexdigest(), scores=scores,
                          peak_sd=before['peak_sd'], identifiable=identifiable, best=str(best))
    tier = [k for k, cell in cells.items() if cell['identifiable']]
    result = compare({k: cell['scores'] for k, cell in cells.items()}, tier, LOCAL)
    checks = opened.old.load(controls)
    noise = {k: dict(production=n) for k, n in checks['noise'].items()}
    montague = {k: dict(production=dict(f1=r['mapped_f1'], burst=r['by_type_recall']['burst']))
                for k, r in checks['ring'].items()}
    return dict(solver=solver, development_only=True, sealed_v6='FROZEN', ship=False,
                kiasort='PENDING_ISSUE', manifest_sha256=sha256(opened.OPENED.read_bytes()).hexdigest(),
                replays=2, metric='15 kHz [150,449850), 3 ticks; same mapping at 7.5 ticks diagnostic only',
                controls=dict(noise=noise, montague=montague), cells=cells, local=result,
                aggregate=opened.aggregate(cells, ()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    run = actions.add_parser('predict')
    run.add_argument('directory', type=Path)
    run.add_argument('--export', action='append', choices=opened.MANIFEST, default=[])
    panel = actions.add_parser('score')
    for name in ('first', 'second', 'controls'):
        panel.add_argument(name, type=Path)
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0' or any(os.environ.get(k+'_NUM_THREADS') != '1'
            for k in ('OPENBLAS', 'OMP', 'MKL', 'NUMBA')):
        parser.error('require single-thread CPU settings and PYTHONHASHSEED=0')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    opened.old.check(set(opened.MANIFEST), set(REFERENCES), 'opened panel')
    if args.action == 'predict':
        predict(args.directory, args.export)
    else:
        report = score(args.first, args.second, args.controls)
        print(json.dumps(report, indent=1, allow_nan=False, default=opened.old.scalar))


if __name__ == '__main__':
    main()
