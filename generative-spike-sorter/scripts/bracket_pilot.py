"""Offline fixed-bank experiment. Endpoint measurements never see spike labels."""
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from calibrated_transient import calibrate
from gensort.objective import Noise
from held_whitening import marginal
from local_pilot import CUTOFF, change_detector, refit
from proposal_union import bank, block
from shared_transient import fit, proposals


INPUTS = ('calibration', 'covariance', 'drive', 'initial', 'reference',
          'monitor', 'refresh', 'post_monitor', 'post_refresh', 'voltage')


def bracket(drive, pre, post, current, alarm):
    """Pool only mutually compatible gains and delays; retain alternatives on alarm."""
    later = calibrate(drive, post)
    if alarm:
        # The optimizer uses the pre-window point; the deletion check visits
        # every interval at both endpoints, including disconnected ones.
        return [a + b if a and b else [] for a, b in zip(current, later, strict=True)]

    # Stacking alone projects away opposite errors at the two endpoints.
    pooled = calibrate(np.concatenate((drive, drive)), np.concatenate((pre, post)))
    power = 2*np.sum(drive*drive)
    bounds = []
    for i, (a, b, joint) in enumerate(zip(current, later, pooled, strict=True)):
        intervals = [{d: (lo, hi) for d, lo, hi, *_ in rows} for rows in (a, b)]
        feasible = []
        for d, lo, hi, point, rss in joint:
            if not all(d in endpoint for endpoint in intervals):
                continue
            lo = max(lo, *(endpoint[d][0] for endpoint in intervals))
            hi = min(hi, *(endpoint[d][1] for endpoint in intervals))
            if lo > hi:
                continue
            gain = min(hi, max(lo, point))
            if gain != point:
                # Exact change in pooled RSS, even if the old point was bounded.
                pulse = np.roll(drive, d, axis=1)
                cross = np.sum(pulse*(pre[:, :, i]+post[:, :, i]))
                rss += (gain-point)*(power*(gain+point)-2*cross)
            feasible.append((d, lo, hi, gain, rss))
        bounds.append(sorted(feasible, key=lambda a: (a[4], abs(a[0]), a[0])))
    return bounds


def replay(path):
    units, coeff = bank()
    shapes = {u.unit_id: u.baseline_amplitude_uv*c[:, int(u.unit_id)]
              for u, c in zip(units, coeff, strict=True)}
    results = []
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(INPUTS):
            raise ValueError('only pilot batches, noise calibration, covariance and voltage allowed')
        for session in zip(*(data[k] for k in INPUTS), strict=True):
            train, cov, drive, initial, reference, *windows = session
            compare = change_detector(drive, reference, cov)
            frozen = calibrate(drive, initial)
            cal = block('training', train)
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            local = marginal(noise, cal.group_ids)
            forecasts = []
            for monitor, pre, later, post, padded in zip(*windows, strict=True):
                statistic = compare(monitor)
                chosen = 'local_subset' if statistic > CUTOFF else 'subset'
                difference = change_detector(drive, monitor, cov)(later)
                current = calibrate(drive, pre)
                bounds = bracket(drive, pre, post, current, difference > CUTOFF)
                held = block('held', padded[2:-2])
                joint, union, budget = proposals(cal, held, units, coeff, noise, local)
                arms = dict(joint=fit(held, units, coeff, noise, joint))
                for prefix, sets in [('', frozen), ('local_', current), ('bracket_', bounds)]:
                    estimates = refit(padded, cov, sets, union, units, coeff, shapes)
                    arms.update((prefix+name, arm) for name, arm in estimates.items())
                forecasts.append(dict(voltage=sha256(padded).hexdigest(), statistic=statistic,
                                      chosen=chosen, current=current, difference=difference,
                                      alarm=difference > CUTOFF, bounds=bounds, budget=budget, arms=arms))
            results.append(dict(frozen=frozen, forecasts=forecasts))
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'union_controls', 'transient_controls', 'pickup_controls', 'subset_controls',
        'pilot_controls', 'bracket_controls', 'independent_eval'} & sys.modules.keys():
        raise RuntimeError('evaluation code loaded in fitting process')
    return results


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
