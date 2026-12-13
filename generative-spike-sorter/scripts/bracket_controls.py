"""Generate paired endpoint controls and score only after two equal forecasts."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from pickup_controls import CORRELATIONS, pilots, windows
from pilot_controls import coverage
from transient_controls import checked_measure
from union_controls import cases


SEEDS = (1790033, 1821041, 1852063, 1883099, 1914127)


def timing_controls(trials, initial, guards):
    drift = [(g*f, d+s) for (g, d), f, s in zip(initial, (.8, 1.2), (1, -1), strict=True)]
    original = list(windows(trials, initial, guards))
    for j, (name, x, ref) in enumerate(original):
        transfer = drift if name.startswith('drift_') else initial
        yield j, name, x, ref, transfer, transfer, transfer
    # Reuse the clip, truth and both batches' noise across timing variants.
    for prefix, after in [('late_', drift), ('revert_', initial)]:
        for j, (name, x, ref) in enumerate(original):
            if name.startswith('drift_'):
                yield j, name.replace('drift_', prefix), x, ref, initial, drift, after
    # The monitor can also signal a step that happened only after the clip.
    for j, (name, x, ref) in enumerate(original):
        if name in ('ringing', 'weak_plus_ringing'):
            yield j, 'after_'+name, x, ref, initial, initial, drift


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
                _, reference = pilots(np.random.default_rng([seed, 2, k]), cov, initial)
                records = []
                for j, name, x, ref, before, during, after in timing_controls(trials, initial, guards):
                    local = np.random.default_rng([seed, 3, k, j])
                    later = np.random.default_rng([seed, 4, k, j])
                    _, monitor = pilots(local, cov, before)
                    _, refresh = pilots(local, cov, before)
                    _, post_monitor = pilots(later, cov, after)
                    _, post_refresh = pilots(later, cov, after)
                    records.append((name, x, ref, monitor, refresh, before, during,
                                    after, post_monitor, post_refresh))
                yield seed, rho, regime, initial, train, cov, drive, fit, reference, records


def stage(target):
    arrays = dict(calibration=[], covariance=[], drive=[], initial=[], reference=[],
                  monitor=[], refresh=[], post_monitor=[], post_refresh=[], voltage=[])
    for session in matrix():
        for name, value in zip(('calibration', 'covariance', 'drive', 'initial', 'reference'),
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
        frozen = output['frozen']
        for trial, row in zip(trials, output['forecasts'], strict=True):
            case, x, ref, _, _, before, during, after, _, _ = trial
            if row['voltage'] != sha256(x).hexdigest():
                raise ValueError('wrong recording')
            current, bounds = row.pop('current'), row.pop('bounds')
            arms = row['arms']
            for name in ('local_point', 'bracket_point'):
                if arms[name]['seeds'] != arms['point']['seeds']:
                    raise ValueError('different union candidates')
            for fit in arms.values():
                for name in ('seeds', 'final', 'unresolved'):
                    if name in fit:
                        fit[name] = checked_measure(ref, fit[name])
            arms['triggered'] = arms[row['chosen']]
            rows.append(dict(seed=seed, rho=rho, regime=regime, case=case,
                             change_before=before != initial, change_during=during != initial,
                             change_after=after != initial, covered_initial=coverage(frozen, initial),
                             frozen_on_clip=coverage(frozen, during), local_on_clip=coverage(current, during),
                             bracket_on_clip=coverage(bounds, during), empty_initial=not all(frozen),
                             empty_local=not all(current), empty_bracket=not all(bounds), **row))
    return dict(forecast_sha256=sha256(data).hexdigest(), rows=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] == 'score':
        print(json.dumps(score(*sys.argv[2:]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage target.npz | score first.json second.json')
