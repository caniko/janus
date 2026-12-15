"""Opened-only ADR-32 ablation. No new detections, time edits or solver changes.

From the sorter directory with BLAS and OMP limited to one thread:
PYTHONPATH=src:scripts:runs/sorrel-051 .venv/bin/python scripts/ownership_v6.py
The inputs and reference boundary are those of autopsy_v5. Compare complete
stdout from separate invocations, not two copies of one cached fit.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import sys

import numpy as np
import torch

import autopsy_v5 as v5
from gensort.inference import footprint as fp, wideband as wb


ARMS = ('sibling', 'field', 'combined', 'protected')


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


def competing_gains(windows, template):
    """Predict four missing time/contact quadrants, one at a time.

    Compare a scaled opposite-fold spike with an event-specific separable
    field. For a held-out block A in [[A, B], [C, D]], the latter predicts
    B @ pinv(rank_one(D)) @ C. Neither fit uses A. Compare total squared
    error on exactly the same samples. An unstable field fit must abstain.
    """
    n, width, channels = windows.shape
    error = np.zeros((2, n))
    for row in (0, 1):
        for col in (0, 1):
            target = windows[:, row::2, col::2]
            other = windows[:, 1-row::2, 1-col::2]
            u, s, vh = np.linalg.svd(other, full_matrices=False)
            b = windows[:, row::2, 1-col::2] @ vh[:, 0, :, None]
            c = u[:, None, :, 0] @ windows[:, 1-row::2, col::2]
            stable = s[:, 0] > s[:, 1]
            b[stable] /= s[stable, 0, None, None]
            error[1, ~stable] = np.inf
            error[1] += np.sum((target - b*c)**2, axis=(1, 2))

            observed = np.ones((width, channels), dtype=bool)
            observed[row::2, col::2] = False
            basis = template[observed]
            power = basis @ basis
            if not power:
                return np.zeros((2, n))
            scale = np.maximum(0, (windows[:, observed] @ basis) / power)
            pulse = scale[:, None, None] * template[None, row::2, col::2]
            error[0] += np.sum((target - pulse)**2, axis=(1, 2))
    return 1 - error / np.sum(windows**2, axis=(1, 2))


def field(block, times, ids):
    """Separate field-supported events, never discard them or relabel bursts."""
    if len(ids) < 18:
        return [], []
    rate = block.clock.rate_hz
    radius = round(.00033*rate)
    t = times[ids]
    valid = fp._supported(block, np.floor(t).astype(int), radius, radius+1)
    burst = np.diff(t) <= .010*rate
    isolated = valid & ~(np.r_[False, burst] | np.r_[burst, False])
    if not isolated.any():
        return [], []
    cut = t[len(t)//2]
    margin = 2*radius + 2
    folds = (valid & (t < cut-margin), valid & (t >= cut+margin))
    if min(mask.sum() for mask in folds) < 8:
        return [], []
    ix = np.flatnonzero(valid)
    waves = fp._windows(block, t[ix], radius)
    # Recenter within each contact half. This cancels the shared median
    # from _windows so a masked contact cannot set the observed baseline.
    for half in (waves[:, :, ::2], waves[:, :, 1::2]):
        half -= np.median(half, axis=2, keepdims=True)
    norm = np.linalg.norm(waves, axis=(1, 2))
    if not norm.all():
        return [], []
    templates = []
    for mask in folds:
        train = mask[ix]
        templates.append(np.median(waves[train] / norm[train, None, None], axis=0))
    if not all(np.any(m) for m in templates) or v5.old.cosine(*templates) < .9:
        return [], []
    selected, guarded = [], []
    for template, train, side in zip(templates, folds, (t >= cut, t < cut), strict=True):
        test = np.flatnonzero((isolated & side)[ix])
        if not len(test):
            continue
        spike, rival = competing_gains(waves[test], template)
        wins = (spike < .5) & (rival >= .36) & (rival - spike >= .1)
        winners = test[wins]
        if not len(winners):
            continue
        selected.extend(ids[i] for i in ix[winners])
        # A field and a local spike can coexist. In the protected arm,
        # retain a call with at least half the usual projected pulse power
        # on the strongest contacts. Both support and scale come from the
        # opposite fold, with no amplitude measurement on a burst required.
        strength = np.linalg.norm(template, axis=0)
        mask = strength >= .75*strength.max()
        pulse = template[:, mask]
        projection = np.einsum('ntc,tc->n', waves[:, :, mask], pulse)
        typical = np.median(projection[train[ix]])
        if typical > 0:
            weak = projection[winners] < typical / np.sqrt(2)
            guarded.extend(ids[i] for i in ix[winners[weak]])
    if not 2 <= len(selected) <= len(ids)//2:
        return [], []
    return selected, guarded if len(guarded) >= 2 else []


def probes(block, fit):
    events = fit.refinement.events
    labels = [e.unit_id for e in events]
    original = [v5.clock(e) for e in events]
    adds, splits, guarded = {}, {}, {}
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
            if ':peak:' in name:
                continue
            if name in children:
                if len(children[name]) == 1:
                    peak = children[name][0]
                    added = sibling(block, events, times, groups, parents, moves, name, peak)
                    adds.update((i, peak) for i in added)
            elif len(block.channel_ids) >= 8:
                # At least four contacts per view; never split a consensus
                # or its anchor, even when the direct transfer abstained.
                root = parents[events[ids[0]].event_id]
                if (name == root or name.startswith(root + ':')) and all(
                        parents[events[i].event_id] == root for i in ids):
                    candidates, weak = field(block, times, ids)
                    splits.update((i, name + ':field') for i in candidates)
                    guarded.update((i, name + ':field') for i in weak)
    out = {}
    for arm, edits in zip(ARMS, (adds, splits, adds | splits, adds | guarded), strict=True):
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
    decisions = probes(block, fit)
    cell = v5.score_opened(key, block, fit, decisions)
    cell['changes'] = [[e.event_id, e.unit_id, label]
                       for e, label in zip(fit.refinement.events, decisions['combined']['labels'], strict=True)
                       if e.unit_id != label]
    cell['protected_vetoes'] = [e.event_id for e, first, second in zip(
        fit.refinement.events, decisions['combined']['labels'], decisions['protected']['labels'], strict=True)
        if first != second]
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
    report = dict(solver=v5.SOLVER, status='FROZEN', ship=False, kiasort='PENDING_ISSUE',
                  manifest_sha256=sha256(v5.OPENED.read_bytes()).hexdigest(),
                  method=dict(
                      scope='Opened development only. Fit and all interventions precede scoring. No new detections, shifts, deletions or duplicate decisions.',
                      sibling='One parent, one direct consensus, CCG dip without burst asymmetry. Opposite-fold anchor admissions only; preserve incumbents and require joint refractoriness.',
                      field='Unattached single-parent trains only. Protect both sides of <=10 ms intervals. Compare an opposite-fold template with a separable field on masked time/contact quadrants. Keep field winners separately.',
                      combined='Disjoint union on frozen labels; no iterative voting. Changes are [event_id, original, combined].',
                      protected='Exploratory after the combined arm. Veto a field split with >=1/2 typical projected power on the strongest contacts (>=3/4 peak strength); require two remaining winners per train. Vetoes list restored event IDs.',
                      limits='Multi-group only; single-group parity is not evidence of cross-group safety. No sealed inference, comparator update or full release qualification.'),
                  aggregate=v5.aggregate(cells, ARMS), controls=rows[0], cells=cells)
    json.dump(report, sys.stdout, allow_nan=False, default=v5.old.scalar, indent=1)
    print()


if __name__ == '__main__':
    main()
