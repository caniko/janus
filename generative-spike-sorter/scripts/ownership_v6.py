"""Opened-only ADR-32 ablation. No new detections, time edits or solver changes.

From the sorter directory with BLAS and OMP limited to one thread:
PYTHONPATH=src:scripts:runs/sorrel-051 .venv/bin/python scripts/ownership_v6.py
The inputs and reference boundary are those of autopsy_v5. Compare complete
stdout from separate invocations, not two copies of one cached fit.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import torch

import autopsy_v5 as v5
from gensort.inference import wideband as wb
from recurring import recurring


ARMS = ('sibling', 'recurring')


def sibling(block, events, times, groups, parents, moves, anchor, peak):
    """Only a single direct, same-parent consensus may acquire anchor calls."""
    residents, source = groups[peak], groups[anchor]
    if len(residents) < 18 or len(source) < 8:
        return []
    root = parents[events[residents[0]].event_id]
    if not anchor.startswith(root + ':'):
        return []
    for i in residents:
        uid = events[i].event_id
        vote = moves[uid]
        if (parents[uid] != root or vote['origin'] != root or vote['target'] != peak
                or not vote['previous'].startswith(root + ':')):
            return []
    if any(parents[events[i].event_id] != root for i in source):
        return []
    rate = block.clock.rate_hz
    ccg = v5.old.ccg(times[source], times[residents], rate)
    if not ccg['dip'] or ccg['burst']:
        return []
    # Use the original held-out likelihood screen, but never demote an
    # incumbent. An ambiguous call keeps its original assignment.
    indices = sorted(residents + source)
    pair = [events[i] for i in indices]
    proposed = v5.core(block, pair, [e.unit_id for e in pair])
    added = [i for i, label in zip(indices, proposed, strict=True)
             if label == peak and events[i].unit_id == anchor]
    if len(added) < 8 or len(added) == len(source):
        return []
    # core's interval solver could have displaced an incumbent. The complete
    # joint train, including all restored incumbents, must be compatible.
    if np.any(np.diff(times[sorted(residents + added)]) < .001*rate):
        return []
    return added


def probes(block, fit, audit=None):
    events = fit.refinement.events
    labels = [e.unit_id for e in events]
    original = [v5.clock(e) for e in events]
    adds, splits = {}, {}
    if events and len(set(block.group_ids)) > 1:
        times = np.asarray(original) - block.start
        groups, children = defaultdict(list), defaultdict(list)
        for i, name in enumerate(labels):
            groups[name].append(i)
        for name in groups:
            anchor, sep, _ = name.partition(':peak:')
            if sep:
                children[anchor].append(name)
        parents = {e.event_id: e.unit_id for e in fit.seeds}
        moves = v5.moves(fit)
        for name, ids in groups.items():
            record = {}
            if audit is not None:
                audit[name] = record
            roots = {parents[events[i].event_id] for i in ids}
            record.update(calls=len(ids), parents=len(roots), peak_children=len(children.get(name, ())))
            if ':peak:' in name:
                record['stop'] = 'incumbent'
                record['anchor_children'] = len(children[name.partition(':peak:')[0]])
                continue
            if name in children:
                record['stop'] = 'anchor'
                if len(children[name]) == 1:
                    peak = children[name][0]
                    added = sibling(block, events, times, groups, parents, moves, name, peak)
                    record['admitted'] = len(added)
                    adds.update((i, peak) for i in added)
                continue
            root = parents[events[ids[0]].event_id]
            if len(roots) != 1 or not (name == root or name.startswith(root + ':')):
                record['stop'] = 'lineage'
                continue
            record['parent'] = root
            candidates = recurring(block, times, ids, record)
            splits.update((i, name + ':recurring') for i in candidates)
    out = {}
    for arm, edits in zip(ARMS, (adds, adds | splits), strict=True):
        names = labels.copy()
        for i, target in edits.items():
            names[i] = target
        series = defaultdict(list)
        for name, tick in zip(names, original, strict=True):
            series[name].append(tick)
        out[arm] = dict(series=dict(series), labels=names, changed=len(edits))
    return out


def worker(key):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if key == 'controls':
        return v5.controls(probes)
    block, _ = v5.voltage(key)
    fit = wb.production(block)
    audit = {}
    decisions = probes(block, fit, audit)
    cell = v5.score_opened(key, block, fit, decisions)
    scores = cell['scores']
    cell['changes'] = [[e.event_id, e.unit_id, label]
                       for e, label in zip(fit.refinement.events, decisions['recurring']['labels'], strict=True)
                       if e.unit_id != label]
    cell['train_delta'] = scores['recurring']['trains'] - scores['production']['trains']
    cell['stops'] = Counter(row['stop'] for row in audit.values())
    cell['splits'] = {name: row for name, row in audit.items() if row['stop'] == 'split'}
    cell['mapped_audit'] = {name: audit[name] for name in dict.fromkeys(
        scores[arm]['mapping'] for arm in ('production', 'sibling')) if name in audit}
    # Post-score attribution only. Test the timing guard against every
    # same-parent non-consensus peer, not just peers with reference hits.
    for name, row in cell['mapped_audit'].items():
        if 'parent' not in row:
            continue
        series = decisions['sibling']['series']
        row['siblings'] = {
            peer: v5.old.ccg(np.asarray(series[name]), np.asarray(series[peer]), block.clock.rate_hz)
            for peer, info in audit.items() if peer != name and info.get('parent') == row['parent']}
    return cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    v5.old.paired_v3.verify_solver(v5.SOLVER)
    v5.old.check(set(v5.MANIFEST), v5.PRIOR.keys() | v5.RETIRED['sealed'].keys(), 'opened only')
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(worker, ['controls', *v5.MANIFEST]))
    cells = dict(zip(v5.MANIFEST, rows[1:], strict=True))
    trains = {arm: sum(cell['scores'][arm]['trains'] for cell in cells.values())
              for arm in ('production', *ARMS)}
    for control in rows[0]['montague'].values():
        base = control['production']
        for arm in ARMS:
            row = control[arm]
            row['delta_tp'] = row['tp'] - base['tp']
            row['delta_calls'] = row['delta_tp'] + row['fp'] - base['fp']
    report = dict(solver=v5.SOLVER, status='FROZEN', ship=False, kiasort='PENDING_ISSUE',
                  manifest_sha256=sha256(v5.OPENED.read_bytes()).hexdigest(),
                  method=dict(
                      scope='Opened development only. Fit and all interventions precede scoring. No new detections, shifts, deletions or duplicate decisions.',
                      sibling='One parent, one direct consensus, CCG dip without burst asymmetry. Opposite-fold anchor admissions only; preserve incumbents and require joint refractoriness.',
                      recurring='Sibling plus one independent Ward bisection per unattached single-parent train and half, on unit directions. Exclude both sides of <=10 ms intervals. Require replicated minority shape, opposite-fold gain and weak local pulse; retain every call.',
                      limits='Multi-group only. No sealed inference, comparator update or release qualification.'),
                  trains=trains, train_delta=trains['recurring']-trains['production'],
                  aggregate=v5.aggregate(cells, ARMS), controls=rows[0], cells=cells)
    json.dump(report, sys.stdout, allow_nan=False, default=v5.old.scalar, indent=1)
    print()


if __name__ == '__main__':
    main()
