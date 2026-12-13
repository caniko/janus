"""Generate anonymous development voltage, then score only sealed union replays."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


SEEDS = (1012013, 1022027, 1033069, 1044071, 1055081)
GAPS = (0, 1, 3, 6, 12, 24, 90)
TOL = 3.  # 0.2 ms at 15 kHz, including fractional offsets


def cases(seed, rho):
    rng = np.random.default_rng(seed)
    cov = np.eye(8)
    cov[0, 4] = cov[4, 0] = rho
    factor = np.linalg.cholesky(cov).T
    calibration = rng.normal(size=(8192, 8)) @ factor
    background = rng.normal(size=(2560, 8)) @ factor
    centers = np.arange(128, 2304, 192)
    phase = rng.uniform(-.45, .45, len(centers))
    gains = rng.uniform(.8, 1.2, (len(centers), 2))
    lag = np.arange(-15, 16, dtype=float)
    trials = [('noise', background, {})]
    for name in [*(f'gap_{d}' for d in GAPS), 'weak_sync', 'common', 'ringing', 'dense']:
        y = background.copy()
        ref = {'0': [], '4': []}
        for i, t in enumerate(centers):
            x = lag-phase[i]
            if name in ('common', 'ringing'):
                # Non-neuronal transients on every channel, unmasked and
                # not used in calibration. Every reported spike is false.
                if name == 'common':
                    wave = -np.exp(-.5*(x/2.8)**2)+.4*np.exp(-.5*((x-6)/3.)**2)
                else:
                    wave = -np.cos(.8*x)*np.exp(-abs(x)/4.)
                y[t-15:t+16] += (20*gains[i, 0]/np.linalg.norm(wave))*wave[:, None]
                continue
            # Independent analytic injection, not the sorter's spline renderer.
            pulse = -np.exp(-.5*(x/1.55)**2)+.32*np.exp(-.5*((x-4)/2.3)**2)
            pulse *= 20/np.linalg.norm(pulse)
            gap = int(name[4:]) if name.startswith('gap_') else 0
            for offset in ((0, 24, 48) if name == 'dense' else (0,)):
                for j, channel in enumerate((0, 4)):
                    center = t+offset+gap*j
                    gain = gains[i, j]*(.55 if name == 'weak_sync' and j else 1.)
                    y[center-15:center+16, channel] += gain*pulse
                    ref[str(channel)].append(float(center+phase[i]))
        trials.append((name, y, ref if ref['0'] else {}))
    return calibration, cov, trials


def matrix():
    for seed in SEEDS:
        for rho in (0., .5, .85):
            yield seed, rho, *cases(seed, rho)


def stage(target):
    calibration, covariance, voltage = [], [], []
    for _, _, train, cov, trials in matrix():
        calibration.append(train)
        covariance.append(cov)
        voltage.append([y for _, y, _ in trials])
    with Path(target).open('xb') as f:
        np.savez(f, calibration=calibration, covariance=covariance, voltage=voltage)


def measure(ref, events):
    from gensort.evaluation import _match_times
    from independent_eval import hard
    out = {}
    for uid, t, offset, _ in events:
        out.setdefault(uid, []).append(t+offset)
    # Known bank: require the actual contact identity as well as reporting
    # the standard permutation-invariant assignment. Do not forgive swaps.
    errors, per_unit = [], {}
    for uid in ('0', '4'):
        a, b = np.asarray(ref.get(uid, [])), np.asarray(out.get(uid, []))
        pairs = _match_times(a, b, TOL)
        errors.extend(abs(a[i]-b[j]) for i, j in pairs)
        per_unit[uid] = [len(pairs), len(b)-len(pairs), len(a)-len(pairs)]
    total = sum(map(len, ref.values()))
    return dict(tp=len(errors), fp=len(events)-len(errors), fn=total-len(errors), per_unit=per_unit,
                median_us=float(np.median(errors)*1e6/15000) if errors else None,
                hungarian_tp=hard(ref, out, TOL)['tp'] if total else 0)


def score(first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('predictions differ between processes')
    rows = []
    for (seed, rho, train, cov, trials), predictions in zip(matrix(), json.loads(data), strict=True):
        for (case, voltage, ref), row in zip(trials, predictions, strict=True):
            if row['voltage'] != sha256(voltage).hexdigest():
                raise ValueError('fixture and forecast differ')
            for fit in row['arms'].values():
                for stage_name in ('seeds', 'final'):
                    fit[stage_name] = measure(ref, fit[stage_name])
            rows.append(dict(seed=seed, rho=rho, case=case, **row))
    return dict(forecast_sha256=sha256(data).hexdigest(), rows=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] == 'score':
        print(json.dumps(score(*sys.argv[2:]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage target.npz | score first.json second.json')
