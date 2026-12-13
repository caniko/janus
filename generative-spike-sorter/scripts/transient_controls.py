"""Anonymous voltage staging and separate scoring for the shared-transient audit."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from union_controls import TOL, cases, measure


SEEDS = (1193003, 1224049, 1255097, 1286113, 1317179)
CORRELATIONS = (0., .5, .85)


def matrix():
    for seed in SEEDS:
        for rho in CORRELATIONS:
            train, cov, trials = cases(seed, rho)
            v = {name: x for name, x, _ in trials}
            ref = {name: times for name, _, times in trials}
            noise = v['noise']
            common = v['common']-noise
            ringing = v['ringing']-noise
            # Same spike shape on all contacts, not two localized sources.
            shared = (v['gap_0']-noise)[:, :1]
            # Sensor mismatch and partial pickup. Shift only the nuisance,
            # never the noise, event clocks or calibration samples.
            delayed = common.copy()
            delayed[1:, 4:] = common[:-1, 4:]
            delayed[0, 4:] = 0.
            off = common.copy()
            off[:, [0, 4]] = 0.
            trials.extend([
                ('shared_spike_shape', noise+shared, {}),
                ('sync_plus_common', v['gap_0']+common, ref['gap_0']),
                ('weak_plus_ringing', v['weak_sync']+ringing, ref['weak_sync']),
                ('sync_minus_shared', v['gap_0']-shared, ref['gap_0']),
                ('gain_skew', noise+common*np.repeat([.8, 1.2], 4), {}),
                ('group_delay', noise+delayed, {}),
                ('off_support', noise+off, {}),
                ('off_support_inverted', noise-off, {}),
            ])
            yield seed, rho, train, cov, trials


def stage(target):
    calibration, covariance, voltage = [], [], []
    for _, _, train, cov, trials in matrix():
        calibration.append(train)
        covariance.append(cov)
        voltage.append([y for _, y, _ in trials])
    with Path(target).open('xb') as f:
        np.savez(f, calibration=calibration, covariance=covariance, voltage=voltage)


def checked_measure(ref, events):
    from candidate_trace import coverage_count
    metrics = measure(ref, events)
    for uid, counts in metrics['per_unit'].items():
        t = [i+d for u, i, d, _ in events if u == uid]
        truth = ref.get(uid, [])
        n = coverage_count(truth, t, TOL)
        if t != sorted(t) or counts != [n, len(t)-n, len(truth)-n]:
            raise ValueError('independent one-to-one counts disagree')
    return metrics


def score(first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('predictions differ between processes')
    rows = []
    for (seed, rho, _, _, trials), predictions in zip(matrix(), json.loads(data), strict=True):
        for (case, voltage, ref), row in zip(trials, predictions, strict=True):
            if row['voltage'] != sha256(voltage).hexdigest():
                raise ValueError('fixture and forecast differ')
            arms = row['arms']
            if arms['fixed']['seeds'] != arms['union']['seeds']:
                raise ValueError('fixed candidate comparison invalid')
            for fit in arms.values():
                for name in ('seeds', 'final'):
                    fit[name] = checked_measure(ref, fit[name])
            rows.append(dict(seed=seed, rho=rho, case=case, **row))
    return dict(forecast_sha256=sha256(data).hexdigest(), rows=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] == 'score':
        print(json.dumps(score(*sys.argv[2:]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage target.npz | score first.json second.json')
