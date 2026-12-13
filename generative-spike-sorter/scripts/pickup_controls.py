"""Separate stimulus/recording generator and scorer for the pickup audit."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from transient_controls import checked_measure
from union_controls import cases


SEEDS = (1398301, 1413017, 1444129, 1475131, 1506199)
CORRELATIONS = (0., .5, .85)


def shifted(signal, lag):
    out = np.zeros_like(signal)
    start, end = max(0, lag), len(signal)+min(0, lag)
    out[start:end] = signal[start-lag:end-lag]
    return out


def pilots(rng, cov, response):
    t = np.arange(-16, 17)
    pulse = np.exp(-.5*(t/3.)**2)*(abs(t) <= 12)
    drive = np.tile(pulse*(6./np.linalg.norm(pulse)), (8, 1))
    drive[1::2] *= -1
    y = rng.normal(size=(*drive.shape, 2)) @ np.linalg.cholesky(cov[::4, ::4]).T
    for i, (g, d) in enumerate(response):
        y[:, :, i] += g*np.stack([shifted(row, d) for row in drive])
    return drive, y


def windows(trials, response, guards):
    wave = {name: x for name, x, _ in trials}
    labels = {name: ref for name, _, ref in trials}
    background = wave['noise']
    broad = wave['common']-background
    ringing = wave['ringing']-background
    shared = np.broadcast_to((wave['gap_0']-background)[:, :1], background.shape)
    delay = broad.copy()
    delay[:, 4:] = shifted(broad[:, 4:], 1)
    off = broad.copy()
    off[:, [0, 4]] = 0.
    stimuli = {
        'common': ('noise', broad), 'ringing': ('noise', ringing),
        'shared_spike_shape': ('noise', shared),
        'sync_plus_common': ('gap_0', broad), 'weak_plus_ringing': ('weak_sync', ringing),
        'sync_minus_shared': ('gap_0', -shared),
        'gain_skew': ('noise', broad*np.repeat([.8, 1.2], 4)),
        'group_delay': ('noise', delay),
        'off_support': ('noise', off), 'off_support_inverted': ('noise', -off),
        'drift_only': ('noise', ringing), 'drift_with_pair': ('gap_0', ringing),
    }
    for name in dict.fromkeys([*wave, *stimuli]):
        source = name
        if name in stimuli:
            source, stimulus = stimuli[name]
            artifact = stimulus.copy()
            for i, (gain, lag) in enumerate(response):
                if name.startswith('drift_'):
                    gain *= (.8, 1.2)[i]
                    lag += (1, -1)[i]
                artifact[:, 4*i] = gain*shifted(stimulus[:, 4*i], lag)
            x = wave[source]+artifact
        else:
            x = wave[source]
        yield name, np.concatenate((guards[:2], x, guards[2:])), labels[source]


def matrix():
    for i, seed in enumerate(SEEDS):
        for rho in CORRELATIONS:
            train, cov, trials = cases(seed, rho)
            rng = np.random.default_rng([seed, 1])
            guards = rng.normal(size=(4, 8)) @ np.linalg.cholesky(cov).T
            mismatch = [(rng.uniform(.65, .9), 1), (rng.uniform(1.1, 1.35), -1)]
            if i % 2:
                mismatch.reverse()
            for regime, response in [('flat', [(1., 0), (1., 0)]), ('unequal', mismatch)]:
                drive, y = pilots(rng, cov, response)
                yield seed, rho, regime, response, train, cov, drive, y, list(windows(trials, response, guards))


def stage(target):
    arrays = dict(calibration=[], covariance=[], drive=[], responses=[], voltage=[])
    for _, _, _, _, train, cov, drive, y, trials in matrix():
        arrays['calibration'].append(train)
        arrays['covariance'].append(cov)
        arrays['drive'].append(drive)
        arrays['responses'].append(y)
        arrays['voltage'].append([x for _, x, _ in trials])
    with Path(target).open('xb') as f:
        np.savez(f, **arrays)


def score(first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('predictions differ between processes')
    rows, calibration = [], []
    for (seed, rho, regime, truth, *_, trials), result in zip(matrix(), json.loads(data), strict=True):
        key = dict(seed=seed, rho=rho, regime=regime)
        for i, ((gain, lag), feasible) in enumerate(zip(truth, result['sets'], strict=True)):
            covered = any(d == lag and l <= gain <= r for d, l, r, *_ in feasible)
            calibration.append(dict(**key, channel=4*i, gain=gain, lag=lag, feasible=feasible, covered=covered))
        for (case, voltage, ref), row in zip(trials, result['forecasts'], strict=True):
            if row['voltage'] != sha256(voltage).hexdigest():
                raise ValueError('wrong recording')
            arms = row['arms']
            if arms['point']['seeds'] != arms['equal']['seeds']:
                raise ValueError('different union candidates')
            for fit in arms.values():
                for name in ('seeds', 'final', 'unresolved'):
                    if name in fit:
                        fit[name] = checked_measure(ref, fit[name])
            rows.append(dict(**key, case=case, **row))
    return dict(forecast_sha256=sha256(data).hexdigest(), calibration=calibration, rows=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] == 'score':
        print(json.dumps(score(*sys.argv[2:]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage target.npz | score first.json second.json')
