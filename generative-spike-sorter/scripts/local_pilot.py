"""Development replay: detect sensor changes without reading the spike window."""
from hashlib import sha256
import json
import sys

import numpy as np
from scipy.stats import chi2
import torch

from calibrated_transient import ACTIVE, LAGS, calibrate, screen
from gensort.objective import Noise
from held_whitening import marginal
from proposal_union import bank, block, report
from shared_transient import fit, proposals
from subset_refit import corrected_block, subset


# Five linearly independent drive shifts on each of two active contacts.
CUTOFF = float(chi2.ppf(.95, len(LAGS)*len(ACTIVE)))


def change_detector(drive, reference, covariance):
    """Two independent monitor batches, neither used for fitting pickup gains."""
    design = np.stack([np.roll(drive, d, axis=1).ravel() for d in LAGS], axis=1)
    if np.any(drive[:, :2]) or np.any(drive[:, -2:]) or np.linalg.matrix_rank(design) != len(LAGS):
        raise ValueError('need a guarded, full-rank pilot')
    basis = np.linalg.qr(design, mode='reduced')[0]
    chol = np.linalg.cholesky(2*covariance[np.ix_(ACTIVE, ACTIVE)])

    def project(pulses):
        if pulses.shape != (*drive.shape, len(ACTIVE)) or not np.isfinite(pulses).all():
            raise ValueError('invalid monitor responses')
        return basis.T @ pulses.reshape(len(design), len(ACTIVE))

    start = project(reference)

    def compare(current):
        z = np.linalg.solve(chol, (project(current)-start).T)
        return float(np.sum(z*z))

    return compare


def refit(padded, covariance, sets, seeds, units, coeff, shapes):
    if not all(sets):
        raw = report(seeds)
        return dict(point=dict(seeds=raw, final=[], unresolved=raw),
                    stable=dict(final=[], unresolved=raw, margins=[]),
                    subset=dict(final=[], unresolved=raw, counts={}, trials=[], gain_vs_null=0., search={}))
    corrected, metric, witness = corrected_block(padded, covariance, sets)
    point = fit(corrected, units, coeff, metric, seeds)
    stable = screen(padded[2:-2, ::4], witness, covariance[0, 4], sets, point['final'], shapes)
    arms = dict(point=point, stable=stable)
    arms['subset'] = subset(padded, covariance, sets, arms, units, coeff, shapes)
    return arms


def replay(path):
    units, coeff = bank()
    shapes = {u.unit_id: u.baseline_amplitude_uv*c[:, int(u.unit_id)]
              for u, c in zip(units, coeff, strict=True)}
    results = []
    keys = ('calibration', 'covariance', 'drive', 'initial', 'reference', 'monitor', 'refresh', 'voltage')
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(keys):
            raise ValueError('only pilot batches, noise calibration, covariance and voltage allowed')
        for session in zip(*(data[k] for k in keys), strict=True):
            train, cov, drive, initial, reference, monitors, updates, clips = session
            compare = change_detector(drive, reference, cov)
            frozen = calibrate(drive, initial)
            cal = block('training', train)
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            local = marginal(noise, cal.group_ids)
            forecasts = []
            for monitor, update, padded in zip(monitors, updates, clips, strict=True):
                # Freeze the decision before fitting either arm. A selected empty
                # set withholds every candidate; it never switches to the other fit.
                statistic = compare(monitor)
                chosen = 'local_subset' if statistic > CUTOFF else 'subset'
                current = calibrate(drive, update)
                held = block('held', padded[2:-2])
                joint, union, budget = proposals(cal, held, units, coeff, noise, local)
                arms = dict(joint=fit(held, units, coeff, noise, joint))
                for prefix, sets in [('', frozen), ('local_', current)]:
                    estimates = refit(padded, cov, sets, union, units, coeff, shapes)
                    arms.update((prefix+name, fit_) for name, fit_ in estimates.items())
                forecasts.append(dict(voltage=sha256(padded).hexdigest(), statistic=statistic,
                                      chosen=chosen, current=current, budget=budget, arms=arms))
            results.append(dict(frozen=frozen, forecasts=forecasts))
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'union_controls', 'transient_controls', 'pickup_controls', 'subset_controls',
        'pilot_controls', 'independent_eval'} & sys.modules.keys():
        raise RuntimeError('evaluation code loaded in fitting process')
    return results


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
