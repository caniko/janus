"""Bounded second fit of collateral abstentions, with the original pilot veto."""
from collections import Counter
import json
import sys

import numpy as np
import torch

import calibrated_transient as pickup
from gensort.contracts import Event
from gensort.inference.refine import refine
from gensort.objective import Noise
from proposal_union import bank, block, report


def mixed_components(events, margins, span):
    """Only individually positive members of vetoed, isolated overlap chains."""
    centers = np.array([e[1] for e in events])
    start = 0
    for stop in [*(np.flatnonzero(np.diff(centers) > span)+1), len(events)]:
        keep = [i for i in range(start, stop) if margins[i] > 0]
        if 0 < len(keep) < stop-start:
            # Both fits are within one sample of the same original seed.
            # Two independent refits can therefore close a gap by four.
            close = ((start and centers[start]-centers[start-1] <= span+4) or
                     (stop < len(events) and centers[stop]-centers[stop-1] <= span+4))
            yield keep, 'oversize' if stop-start > 8 else 'guard' if close else 'eligible'
        start = stop


def corrected_block(padded, covariance, sets):
    means = np.stack([padded[:, 1:4].mean(1), padded[:, 5:8].mean(1)], axis=1)
    witness = np.lib.stride_tricks.sliding_window_view(means, 5, axis=0)[:, :, ::-1]
    corrected = padded[2:-2].copy()
    cov = covariance[np.ix_(pickup.ACTIVE, pickup.ACTIVE)]
    for i, channel in enumerate(pickup.ACTIVE):
        delay, _, _, gain, _ = sets[i][0]
        corrected[:, channel] -= gain*witness[:, i, delay+2]
        cov[i, i] += gain*gain/3
    metric = Noise(np.eye(8)[list(pickup.ACTIVE)], np.zeros((2, 4)), cov)
    return block('held', corrected), metric, witness


def subset(padded, covariance, sets, arms, units, coeff, shapes):
    point, stable = arms['point'], arms['stable']
    events = point['final']
    groups = list(mixed_components(events, stable['margins'], len(coeff[0])+3))
    stats = Counter()
    candidates = []
    for keep, status in groups:
        stats[status] += len(keep)
        if status == 'eligible':
            candidates.append(keep)
    result = dict(final=stable['final'], unresolved=stable['unresolved'], counts=stats,
                  trials=[], gain_vs_null=0., search=Counter())
    if not candidates:
        return result
    held, noise, witness = corrected_block(padded, covariance, sets)
    # The union separates same-unit seeds by at least three samples. Use
    # their original positions and amplitudes, never recenter the bounds.
    origins = {(uid, t+d): (t, gain) for uid, t, _, gain in point['seeds'] for d in (-1, 0, 1)}
    versions = {u.unit_id: u.template_version for u in units}
    accepted = {}
    for keep in candidates:
        seeds = []
        for i in keep:
            uid, center = events[i][:2]
            t, gain = origins[uid, center]
            seeds.append(Event(event_id=str(i), unit_id=uid, template_version=versions[uid],
                               segment_id=held.clock.segment_id, clock_id=held.clock.clock_id,
                               sample_index=t, fractional_offset=0., time_seconds=held.clock.seconds(t),
                               amplitude_rel=gain, status='provisional'))
        fit = refine(held, noise, units, coeff, seeds, penalty=pickup.PENALTY,
                     hypotheses=4, iterations=16, backend='quadratic', sparse=True)
        for trace in fit.trace:
            if 'after' not in trace or trace['after'] > trace['before']:
                raise ValueError('incomplete or worsening refit')
            result['gain_vs_null'] += trace['alternatives'][0]['score']-trace['after']
            result['search'].update(a['status'] for a in trace['alternatives'])
            stats['truncated'] += int(trace['truncated'])
        stats['fit_rejected'] += len(fit.rejected)
        proposed = report(fit.events)
        # Other chains have disjoint support, even after both timing updates.
        audit = pickup.screen(padded[2:-2, ::4], witness, covariance[0, 4], sets, proposed, shapes)
        for e, row, margin in zip(fit.events, proposed, audit['margins'], strict=True):
            i = int(e.event_id)
            retain = row in audit['final']
            result['trials'].append([i, row, margin, retain])
            if retain:
                accepted[i] = row
            else:
                stats['revetoed'] += 1
    stats['rescued'] = len(accepted)
    result['final'] = sorted([*stable['final'], *accepted.values()], key=lambda e: (e[1]+e[2], e[0]))
    unresolved = {tuple(e) for e in stable['unresolved']}
    result['unresolved'] = [e for i, e in enumerate(events) if i not in accepted and tuple(e) in unresolved]
    return result


def replay(path):
    units, coeff = bank()
    shapes = {u.unit_id: u.baseline_amplitude_uv*c[:, int(u.unit_id)]
              for u, c in zip(units, coeff, strict=True)}
    out = []
    with np.load(path, allow_pickle=False) as data:
        keys = ('calibration', 'covariance', 'drive', 'responses', 'voltage')
        if set(data.files) != set(keys):
            raise ValueError('only calibration recordings, covariance and voltage allowed')
        for x, cov, drive, responses, trials in zip(*(data[k] for k in keys), strict=True):
            sets = pickup.calibrate(drive, responses)
            train = block('training', x)
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            models = noise, pickup.marginal(noise, train.group_ids), pickup.profile_shared(noise)
            forecasts = []
            for y in trials:
                row = pickup.predict(train, y, models, sets, units, coeff, shapes)
                row['arms']['subset'] = subset(y, cov, sets, row['arms'], units, coeff, shapes)
                forecasts.append(row)
            out.append(dict(sets=sets, forecasts=forecasts))
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'union_controls', 'transient_controls', 'pickup_controls', 'subset_controls',
        'independent_eval'} & sys.modules.keys():
        raise RuntimeError('evaluation code loaded in fitting process')
    return out


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
