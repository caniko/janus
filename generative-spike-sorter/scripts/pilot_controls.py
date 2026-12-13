"""Independent pilot batches, paired drift timing controls and sealed scoring."""
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np

from pickup_controls import CORRELATIONS, pilots, windows
from transient_controls import checked_measure
from union_controls import cases


SEEDS = (1632011, 1663013, 1694067, 1725053, 1756049)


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
                drift = [(g*f, d+s) for (g, d), f, s in zip(initial, (.8, 1.2), (1, -1), strict=True)]
                held = [(j, *row) for j, row in enumerate(windows(trials, initial, guards))]
                # Same held voltage and pilot noise; move only the change time.
                paired = [(j, name.replace('drift_', 'late_'), x, ref)
                          for j, name, x, ref in held if name.startswith('drift_')]
                records = []
                for j, name, x, ref in chain(held, paired):
                    before = drift if name.startswith('drift_') else initial
                    during = drift if name.startswith(('drift_', 'late_')) else initial
                    local = np.random.default_rng([seed, 3, k, j])
                    _, monitor = pilots(local, cov, before)
                    _, refresh = pilots(local, cov, before)
                    records.append((name, x, ref, monitor, refresh, before, during))
                yield seed, rho, regime, initial, train, cov, drive, fit, reference, records


def stage(target):
    arrays = dict(calibration=[], covariance=[], drive=[], initial=[], reference=[],
                  monitor=[], refresh=[], voltage=[])
    for _, _, _, _, train, cov, drive, fit, reference, records in matrix():
        arrays['calibration'].append(train)
        arrays['covariance'].append(cov)
        arrays['drive'].append(drive)
        arrays['initial'].append(fit)
        arrays['reference'].append(reference)
        arrays['monitor'].append([r[3] for r in records])
        arrays['refresh'].append([r[4] for r in records])
        arrays['voltage'].append([r[1] for r in records])
    with Path(target).open('xb') as f:
        np.savez(f, **arrays)


def coverage(sets, response):
    return [any(k == d and lo <= g <= hi for k, lo, hi, *_ in feasible)
            for (g, d), feasible in zip(response, sets, strict=True)]


def score(first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('predictions differ between processes')
    rows = []
    for session, output in zip(matrix(), json.loads(data), strict=True):
        seed, rho, regime, initial, *_, trials = session
        frozen = output['frozen']
        for trial, row in zip(trials, output['forecasts'], strict=True):
            case, x, ref, _, _, before, during = trial
            if row['voltage'] != sha256(x).hexdigest():
                raise ValueError('wrong recording')
            current = row.pop('current')
            arms = row['arms']
            if arms['point']['seeds'] != arms['local_point']['seeds']:
                raise ValueError('different union candidates')
            for fit in arms.values():
                for name in ('seeds', 'final', 'unresolved'):
                    if name in fit:
                        fit[name] = checked_measure(ref, fit[name])
            arms['triggered'] = arms[row['chosen']]
            rows.append(dict(seed=seed, rho=rho, regime=regime, case=case,
                             change_before=before != initial, change_during=during != initial,
                             covered_initial=coverage(frozen, initial), covered_local=coverage(current, before),
                             frozen_on_clip=coverage(frozen, during), local_on_clip=coverage(current, during),
                             empty_initial=not all(frozen), empty_local=not all(current), **row))
    return dict(forecast_sha256=sha256(data).hexdigest(), rows=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] == 'score':
        print(json.dumps(score(*sys.argv[2:]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage target.npz | score first.json second.json')
