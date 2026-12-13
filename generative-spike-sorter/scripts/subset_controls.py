"""Fresh pickup sessions. Stage anonymous arrays; score only after two forecasts agree."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from pickup_controls import CORRELATIONS, pilots, windows
from transient_controls import checked_measure
from union_controls import cases


SEEDS = (1423043, 1454057, 1485059, 1516103, 1547119)


def matrix():
    for i, seed in enumerate(SEEDS):
        for rho in CORRELATIONS:
            train, cov, trials = cases(seed, rho)
            rng = np.random.default_rng([seed, 1])
            guards = rng.normal(size=(4, 8)) @ np.linalg.cholesky(cov).T
            unequal = [(rng.uniform(.65, .9), 1), (rng.uniform(1.1, 1.35), -1)]
            if i % 2:
                unequal.reverse()
            for regime, response in [('flat', [(1., 0), (1., 0)]), ('unequal', unequal)]:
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
            stable, subset = arms['stable'], arms['subset']
            rescued = [event for _, event, _, keep in subset['trials'] if keep]
            if sorted(subset['final']) != sorted(stable['final']+rescued):
                raise ValueError('non-additive refit')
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
