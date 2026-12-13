"""Development-only pickup calibration and fixed-bank prediction. No labels."""
from hashlib import sha256
import json
import sys

import numpy as np
from scipy.stats import chi2
import torch

from gensort.model import cubic
from gensort.objective import Noise
from held_whitening import marginal
from proposal_union import bank, block, report
from shared_transient import fit, profile_shared, proposals


ACTIVE = (0, 4)
LAGS = range(-2, 3)
PENALTY = 12.


def calibrate(drive, responses):
    """Invert a simultaneous Gaussian test in the span of five pilot shifts.

    Known unit innovation variance, independent pilot samples. Bonferroni
    across the two active contacts allows correlated measurement errors.
    Each returned row is (delay, lower gain, upper gain, point gain, RSS).
    """
    if np.any(drive[:, :2]) or np.any(drive[:, -2:]):
        raise ValueError('pilot needs two zero guard samples on both sides')
    x = np.stack([np.roll(drive, d, axis=1).ravel() for d in LAGS], axis=1)
    if np.linalg.matrix_rank(x) != len(LAGS):
        raise ValueError('unidentifiable pilot')
    q, design = np.linalg.qr(x, mode='reduced')
    y = q.T @ responses.reshape(len(x), 2)
    cutoff = chi2.ppf(.975, len(LAGS))
    sets = []
    for channel in y.T:
        feasible = []
        for delay, column in zip(LAGS, design.T, strict=True):
            power = column @ column
            gain = (column @ channel)/power
            rss = np.linalg.norm(channel-gain*column)**2
            if rss > cutoff:
                continue
            radius = np.sqrt((cutoff-rss)/power)
            lo, hi = max(.25, gain-radius), min(2., gain+radius)
            if lo <= hi:
                point = min(hi, max(lo, gain))
                feasible.append((delay, lo, hi, point, rss+power*(point-gain)**2))
        sets.append(sorted(feasible, key=lambda a: (a[4], abs(a[0]), a[0])))
    return sets


def deletion_margin(b, projections, sets, rho):
    """Minimum determinant-scaled gain over deleting one fixed spike.

    Active channel first. For fixed lag pair and other gain h, the margin
    is concave in the spike channel's gain g. Check both endpoints, then
    minimize the remaining quadratic over h, including interior minima.
    """
    minimum = np.inf
    for d, lo, hi, *_ in sets[0]:
        for g in (lo, hi):
            a = b[0]-g*projections[0, d+2]-PENALTY*(1+g*g/3)
            for k, left, right, *_ in sets[1]:
                slope = rho*projections[1, k+2]
                points = [left, right]
                if a > 0:
                    vertex = -1.5*slope/a
                    if left < vertex < right:
                        points.append(vertex)
                for h in points:
                    margin = a*(1+h*h/3)+h*slope-rho*b[1]+PENALTY*rho*rho
                    minimum = min(minimum, margin)
    return float(minimum)


def screen(active, witnesses, rho, sets, events, shapes):
    """Conditional single-deletion audit, not a global event-set certificate."""
    if not events:
        return dict(final=[], unresolved=[], margins=[])
    ids, centers, offsets, gains = zip(*events)
    centers = np.asarray(centers)
    weights = cubic(torch.arange(-2, 3)-torch.tensor(offsets, dtype=torch.float64)[:, None]).numpy()
    waves = [gain*np.convolve(shapes[uid], w) for uid, gain, w in zip(ids, gains, weights, strict=True)]
    radius = len(waves[0])//2
    residual = active.copy()
    for uid, t, s in zip(ids, centers, waves, strict=True):
        residual[t-radius:t+radius+1, ACTIVE.index(int(uid))] -= s
    margins = []
    for uid, t, s in zip(ids, centers, waves, strict=True):
        sl = slice(t-radius, t+radius+1)
        b = s @ residual[sl]
        proj = np.einsum('t,tcd->cd', s, witnesses[sl])
        i = ACTIVE.index(int(uid))
        b[i] += .5*(s @ s)
        order = [i, 1-i]
        margins.append(deletion_margin(b[order], proj[order], [sets[i], sets[1-i]], rho))
    # Never leave neighbors scored against a spike just removed from their support.
    kept, unresolved = [], []
    start = 0
    for stop in [*(np.flatnonzero(np.diff(centers) > 2*radius)+1), len(events)]:
        target = kept if min(margins[start:stop]) > 0 else unresolved
        target.extend(events[start:stop])
        start = stop
    return dict(final=kept, unresolved=unresolved, margins=margins)


def predict(train, padded, models, sets, units, coeff, shapes):
    noise, local, shared = models
    x = padded[2:-2]
    held = block('held', x)
    joint, union, budget = proposals(train, held, units, coeff, noise, local)
    arms = dict(joint=fit(held, units, coeff, noise, joint),
                equal=fit(held, units, coeff, shared, union))
    if all(sets):
        # Sensor references have independent noise, disjoint supports and
        # unit gain. A single time shift per reference preserves whiteness.
        means = np.stack([padded[:, 1:4].mean(1), padded[:, 5:8].mean(1)], axis=1)
        witnesses = np.lib.stride_tricks.sliding_window_view(means, 5, axis=0)[:, :, ::-1]
        corrected = x.copy()
        cov = noise.covariance[np.ix_(ACTIVE, ACTIVE)]
        for i, channel in enumerate(ACTIVE):
            delay, _, _, gain, _ = sets[i][0]
            corrected[:, channel] -= gain*witnesses[:, i, delay+2]
            cov[i, i] += gain*gain/3
        metric = Noise(noise.coordinates[list(ACTIVE)], noise.phi[list(ACTIVE)], cov)
        point = fit(block('held', corrected), units, coeff, metric, union)
        arms['point'] = point
        arms['stable'] = screen(x[:, ACTIVE], witnesses, cov[0, 1], sets, point['final'], shapes)
    else:
        arms['point'] = dict(seeds=report(union), final=[], unresolved=report(union))
        arms['stable'] = dict(final=[], unresolved=report(union), margins=[])
    return dict(voltage=sha256(padded).hexdigest(), budget=budget, arms=arms)


def replay(path):
    units, coeff = bank()
    shapes = {u.unit_id: u.baseline_amplitude_uv*c[:, int(u.unit_id)]
              for u, c in zip(units, coeff, strict=True)}
    out = []
    with np.load(path, allow_pickle=False) as data:
        keys = ('calibration', 'covariance', 'drive', 'responses', 'voltage')
        if set(data.files) != set(keys):
            raise ValueError('only calibration recordings, covariance and voltage allowed')
        for train, cov, drive, responses, trials in zip(*(data[k] for k in keys), strict=True):
            sets = calibrate(drive, responses)
            cal = block('training', train)
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            models = noise, marginal(noise, cal.group_ids), profile_shared(noise)
            forecasts = [predict(cal, y, models, sets, units, coeff, shapes) for y in trials]
            out.append(dict(sets=sets, forecasts=forecasts))
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'union_controls', 'transient_controls', 'pickup_controls', 'independent_eval'} & sys.modules.keys():
        raise RuntimeError('evaluation code loaded in fitting process')
    return out


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
