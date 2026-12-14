"""Sealed timing controls with and without a continuous shared nuisance."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from bracket_controls import timing_controls
from pickup_controls import CORRELATIONS, pilots
from pilot_controls import coverage
from transient_controls import checked_measure
from union_controls import cases


SEEDS = (1951019, 1982057, 2013083, 2044099, 2075117)


def add_drive(x, drive, outside, inside, support):
    """Independent broadband pickup per quartet; known only to the generator."""
    y = x.copy()
    t = np.arange(2, len(x)-2)
    for i, ((g, d), (alt, lag)) in enumerate(zip(outside, inside, strict=True)):
        y[:, 4*i+1:4*i+4] += drive[:, i, None]
        y[t, 4*i] += np.where(support, alt*drive[t-lag, i], g*drive[t-d, i])
    return y


def conditions(seed, trials, initial, guards):
    original = list(timing_controls(trials, initial, guards))
    yield from original
    # Infer the injected artifact support from the two noiselessly paired
    # synthetic fixtures. This mask and the true drive never leave evaluation.
    waves = {name: x for name, x, _ in trials}
    support = waves['ringing'][:, 1] != waves['noise'][:, 1]
    support = np.convolve(support.astype(int), np.ones(5, dtype=int), 'same') > 0
    drive = np.random.default_rng([seed, 5]).normal(size=(len(support)+4, 2))
    for prefix, names in [('driven_', ('noise', 'gap_0', 'weak_sync', 'ringing',
                                       'revert_only', 'revert_with_pair')),
                          ('hidden_', ('revert_only', 'revert_with_pair'))]:
        for j, name, x, ref, before, during, after in original:
            if name in names:
                outside = initial if prefix == 'hidden_' else during
                y = add_drive(x, drive, outside, during, support)
                yield j, prefix+name, y, ref, before, during, after


def matrix():
    for i, seed in enumerate(SEEDS):
        for rho in CORRELATIONS:
            train, cov, trials = cases(seed, rho)
            rng = np.random.default_rng([seed, 1])
            guards = rng.normal(size=(4, 8)) @ np.linalg.cholesky(cov).T
            unequal = [(rng.uniform(.65, .9), 1), (rng.uniform(1.1, 1.35), -1)]
            if i % 2:
                unequal.reverse()
            for k, (regime, initial) in enumerate([('flat', [(1., 0), (1., 0)]), ('unequal', unequal)]):
                drive, fit = pilots(rng, cov, initial)
                records = []
                for j, name, x, ref, before, during, after in conditions(seed, trials, initial, guards):
                    local = np.random.default_rng([seed, 3, k, j])
                    later = np.random.default_rng([seed, 4, k, j])
                    _, monitor = pilots(local, cov, before)
                    _, refresh = pilots(local, cov, before)
                    _, post_monitor = pilots(later, cov, after)
                    _, post_refresh = pilots(later, cov, after)
                    records.append((name, x, ref, monitor, refresh, before, during,
                                    after, post_monitor, post_refresh))
                yield seed, rho, regime, initial, train, cov, drive, fit, records


def stage(target):
    arrays = dict(calibration=[], covariance=[], drive=[], initial=[],
                  monitor=[], refresh=[], post_monitor=[], post_refresh=[], voltage=[])
    for session in matrix():
        for name, value in zip(('calibration', 'covariance', 'drive', 'initial'),
                               session[4:-1], strict=True):
            arrays[name].append(value)
        for name, index in [('monitor', 3), ('refresh', 4), ('post_monitor', 8),
                            ('post_refresh', 9), ('voltage', 1)]:
            arrays[name].append([row[index] for row in session[-1]])
    with Path(target).open('xb') as f:
        np.savez(f, **arrays)


def score(first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('predictions differ between processes')
    rows = []
    for session, output in zip(matrix(), json.loads(data), strict=True):
        seed, rho, regime, initial, *_, trials = session
        for trial, row in zip(trials, output['forecasts'], strict=True):
            case, x, ref, _, _, _, during, *_ = trial
            if row['voltage'] != sha256(x).hexdigest():
                raise ValueError('wrong recording')
            arms = row['arms']
            for name in ('witness_point', 'bracket_point'):
                if arms[name]['seeds'] != arms['point']['seeds']:
                    raise ValueError('different union candidates')
            for fit in arms.values():
                for name in ('seeds', 'final', 'unresolved'):
                    if name in fit:
                        fit[name] = checked_measure(ref, fit[name])
            # In hidden controls the transfer at the artifact differs from
            # the one between artifacts. Report agreement with both.
            outside = initial if case.startswith('hidden_') else during
            rows.append(dict(seed=seed, rho=rho, regime=regime, case=case,
                             target=during, outside=outside,
                             witness_at_event=coverage(row['witness'], during),
                             witness_outside=coverage(row['witness'], outside),
                             bracket_at_event=coverage(row.pop('bounds'), during), **row))
    return dict(forecast_sha256=sha256(data).hexdigest(), rows=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] == 'score':
        print(json.dumps(score(*sys.argv[2:]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage target.npz | score first.json second.json')
