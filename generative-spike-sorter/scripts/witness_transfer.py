"""Development only: estimate pickup from voltage outside all proposed spikes."""
from hashlib import sha256
from itertools import chain
import json
import sys

import numpy as np
from scipy.stats import chi2, norm
import torch

from bracket_pilot import bracket
from calibrated_transient import ACTIVE, LAGS, calibrate
from gensort.inference.transfer import _score_proposals, _select_seeds
from gensort.objective import Noise
from held_whitening import marginal
from local_pilot import CUTOFF, change_detector, refit
from proposal_union import bank, block, bounded_union
from shared_transient import fit


# Same per-contact error budget as the pilot diagnostic. Not calibrated
# coverage after selecting the time mask or testing for excitation.
LIMIT = float(chi2.ppf(.975, len(LAGS)))
EXCITATION = float(norm.ppf(.975))


def clean_rows(n, centers, radius):
    # The fit can move a center by one sample. Both this estimate and the
    # spike fit shift witness samples by up to two, possibly in opposite ways.
    reach = radius + 1 + 2*max(LAGS)
    clean = np.ones(n, dtype=bool)
    for t in centers:
        clean[max(t-reach, 0):t+reach+1] = False
    return np.flatnonzero(clean)


def identify(quartet, rows):
    """Invert a projected residual test with a separate noisy instrument.

    At the correct lag and gain, active - g*mean(last two witnesses) has
    variance 1+g²/2 and is independent of the first witness for a fixed mask.
    Return a set only for a unique lag and a gain bounded by data on both sides.
    """
    if len(rows) < len(LAGS):
        return [], 'short', None
    t = rows + 2  # two acquired guard frames
    indices = t[:, None] - np.asarray(LAGS)
    instrument = quartet[indices, 1]
    if np.linalg.matrix_rank(instrument) != len(LAGS):
        return [], 'rank', None
    proxy = (quartet[indices, 2] + quartet[indices, 3])*.5
    origin = LAGS.index(0)
    z = instrument[:, origin]
    excitation = float((z @ proxy[:, origin])/np.sqrt(.5*(z @ z)))
    if excitation <= EXCITATION:
        return [], 'silent', excitation
    basis = np.linalg.qr(instrument, mode='reduced')[0]
    active = basis.T @ quartet[t, 0]
    projected = basis.T @ proxy
    c = active @ active - LIMIT
    intervals = []
    for delay, w in zip(LAGS, projected.T, strict=True):
        # ||active-g*w||² <= LIMIT*(1+g²/2). Do not manufacture a
        # bounded estimate by clipping an unbounded confidence set.
        a, b = w @ w - LIMIT/2, w @ active
        if a <= 0:
            return [], 'weak', excitation
        disc = b*b - a*c
        if disc < 0:
            continue
        root = np.sqrt(disc)
        lo, hi = (b-root)/a, (b+root)/a
        if hi < .25 or lo > 2.:
            continue
        if lo <= .25 or hi >= 2.:
            return [], 'boundary', excitation
        intervals.append((delay, lo, hi, w))
    if len(intervals) != 1:
        return [], 'ambiguous' if intervals else 'incompatible', excitation
    delay, lo, hi, w = intervals[0]
    # Positive stationary point of the variance-normalized loss. The
    # interior positive interval implies b>0 and brackets this minimum.
    b = w @ active
    h = w @ w - .5*(active @ active)
    r = np.hypot(h, np.sqrt(2.)*b)
    gain = 2*b/(r+h) if h >= 0 else (r-h)/b
    residual = active - gain*w
    score = (residual @ residual)/(1 + gain*gain/2)
    return [(delay, lo, hi, gain, score)], 'supported', excitation


def candidates(train, held, units, coeff, noise, local):
    # Retain centers even if later suppressed, deduplicated or capped.
    joint, raw = [_score_proposals(held, units, coeff, 7., 'reference', metric, train)
                  for metric in (noise, local)]
    centers = sorted({t for _, t, *_ in chain(joint, raw)})
    seeds = _select_seeds(held, joint)
    scores = {(unit.key, t): score for score, t, unit, _, _ in raw}
    union, budget = bounded_union(seeds, _select_seeds(held, raw), scores, len(coeff[0])//2+3)
    return centers, seeds, union, budget


def replay(path):
    units, coeff = bank()
    shapes = {u.unit_id: u.baseline_amplitude_uv*c[:, int(u.unit_id)]
              for u, c in zip(units, coeff, strict=True)}
    out = []
    keys = ('calibration', 'covariance', 'drive', 'initial', 'monitor', 'refresh',
            'post_monitor', 'post_refresh', 'voltage')
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(keys):
            raise ValueError('only calibration, covariance, comparator pilots and voltage allowed')
        for train, cov, drive, initial, *windows in zip(*(data[k] for k in keys), strict=True):
            cal = block('training', train)
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            local = marginal(noise, cal.group_ids)
            frozen = calibrate(drive, initial)
            forecasts = []
            for monitor, pre, later, post, padded in zip(*windows, strict=True):
                held = block('held', padded[2:-2])
                centers, seeds, union, budget = candidates(cal, held, units, coeff, noise, local)
                rows = clean_rows(len(padded)-4, centers, len(coeff[0])//2+2)
                estimates = [identify(padded[:, ch:ch+4], rows) for ch in ACTIVE]
                sets, reasons, excitation = zip(*estimates, strict=True)
                # Comparator only. Never fall back to a pilot on insufficient evidence.
                alarm = change_detector(drive, monitor, cov)(later) > CUTOFF
                bounds = bracket(drive, pre, post, calibrate(drive, pre), alarm)
                arms = dict(joint=fit(held, units, coeff, noise, seeds))
                for prefix, supported in [('', frozen), ('bracket_', bounds), ('witness_', sets)]:
                    estimates = refit(padded, cov, supported, union, units, coeff, shapes)
                    arms.update((prefix+name, arm) for name, arm in estimates.items())
                forecasts.append(dict(voltage=sha256(padded).hexdigest(), centers=centers,
                                      usable=len(rows), excitation=excitation, reasons=reasons,
                                      witness=sets, bounds=bounds, alarm=alarm, budget=budget, arms=arms))
            out.append(dict(frozen=frozen, forecasts=forecasts))
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'union_controls', 'transient_controls', 'pickup_controls', 'subset_controls',
        'pilot_controls', 'bracket_controls', 'witness_controls', 'independent_eval'} & sys.modules.keys():
        raise RuntimeError('evaluation code loaded in fitting process')
    return out


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
