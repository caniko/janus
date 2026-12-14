"""Development only: test for and profile local pickup on disjoint references."""
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from calibrated_transient import ACTIVE, LAGS, PENALTY, calibrate
from gensort.model import cubic
from gensort.objective import Noise
from held_whitening import marginal
from local_pilot import refit
from proposal_union import bank, block
from shared_transient import fit
from witness_transfer import EXCITATION, candidates, clean_rows, identify


def profile(y, proxy):
    """Minimum RSS for each residual, including zero pickup, over all shifts.

    Eliminating an arbitrary common waveform observed by two unit-noise
    references leaves ||y-g*w||²/(1+g²/2). At negative correlation the
    interior positive stationary point is a maximum, so use endpoints only.
    """
    power = np.einsum('nt,nt->n', y, y)
    cross = np.einsum('nt,ntd->nd', y, proxy)
    energy = np.einsum('ntd,ntd->nd', proxy, proxy)
    h = energy - .5*power[:, None]
    r = np.hypot(h, np.sqrt(2.)*cross)
    positive = cross > 0
    gain = np.full_like(h, .25)
    np.divide(2*cross, r+h, out=gain, where=positive & (h >= 0))
    np.divide(r-h, cross, out=gain, where=positive & (h < 0))
    np.clip(gain, .25, 2., out=gain)

    def rss(g):
        return (power[:, None] + g*(g*energy-2*cross))/(1 + .5*g*g)

    best = np.minimum(rss(gain), rss(2.)).min(axis=1)
    return power, np.minimum(power, best)


def interval(padded, events, shapes):
    """Audit fixed raw union events without a pilot or a between-event fit."""
    if not events:
        return [], {key: dict(final=[], unresolved=[]) for key in ('none', 'always', 'local')}
    ids, centers, offsets, gains = zip(*events)
    channels = np.array([int(uid) for uid in ids])
    centers = np.asarray(centers)
    weights = cubic(torch.arange(-2, 3)-torch.tensor(offsets, dtype=torch.float64)[:, None]).numpy()
    waves = np.stack([a*np.convolve(shapes[uid], w)
                      for uid, a, w in zip(ids, gains, weights, strict=True)])
    radius = waves.shape[1]//2
    t = centers[:, None] + np.arange(-radius, radius+1) + 2  # two acquired guards
    ch = channels[:, None]
    residual = padded[:, ::4].copy()
    np.subtract.at(residual, (t, ch//4), waves)
    with_spike = residual[t, ch//4]
    # The first witness tests for shared voltage. Neither the raw fit nor
    # the artifact profile uses its voltage, even when the test fires.
    held = padded[t, ch+1]
    shifted = t[:, :, None] - np.asarray(LAGS)
    proxy = .5*(padded[shifted, ch[:, :, None]+2]+padded[shifted, ch[:, :, None]+3])
    w = proxy[:, :, LAGS.index(0)]
    norm = np.linalg.norm(w, axis=1)
    z = np.divide(np.einsum('nt,nt->n', held, w), norm, out=np.zeros_like(norm), where=norm > 0)
    raw, artifact = profile(with_spike, proxy)
    deleted, null = profile(with_spike + waves, proxy)
    plain = .5*(deleted-raw)-PENALTY
    adjusted = .5*(null-artifact)-PENALTY
    local = np.where(z > EXCITATION, adjusted, plain)
    audit = np.column_stack((z, raw, deleted, artifact, null)).tolist()
    arms = {}
    for key, margins in [('none', plain), ('always', adjusted), ('local', local)]:
        # The conditional loss is marginal on one active channel, not the
        # joint proposal likelihood. Only same-channel neighbors enter it.
        keep = np.zeros(len(events), dtype=bool)
        for channel in ACTIVE:
            index = np.flatnonzero(channels == channel)
            if not len(index):
                continue
            for group in np.split(index, np.flatnonzero(np.diff(centers[index]) > 2*radius)+1):
                keep[group] = np.all(margins[group] > 0)
        arms[key] = dict(final=[events[i] for i in np.flatnonzero(keep)],
                         unresolved=[events[i] for i in np.flatnonzero(~keep)])
    return audit, arms


def replay(path):
    units, coeff = bank()
    shapes = {u.unit_id: u.baseline_amplitude_uv*c[:, int(u.unit_id)]
              for u, c in zip(units, coeff, strict=True)}
    keys = ('calibration', 'covariance', 'drive', 'initial', 'voltage')
    out = []
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(keys):
            raise ValueError('only calibration, covariance, comparator pilot and voltage allowed')
        for train, cov, drive, initial, windows in zip(*(data[k] for k in keys), strict=True):
            expected = np.eye(8)
            expected[0, 4] = expected[4, 0] = cov[0, 4]
            if not np.array_equal(cov, expected):
                raise ValueError('need independent unit-noise reference contacts')
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            cal = block('training', train)
            # Even an additive reference-energy constant affects the optimizer's
            # relative stopping test. Fit only the two active coordinates.
            active = Noise(noise.coordinates[::4], noise.phi[::4], cov[::4, ::4])
            marginal_noise = marginal(noise, cal.group_ids)
            frozen = calibrate(drive, initial)
            forecasts = []
            for padded in windows:
                held = block('held', padded[2:-2])
                centers, joint, union, budget = candidates(cal, held, units, coeff, noise, marginal_noise)
                base = fit(held, units, coeff, noise, joint)
                raw = fit(held, units, coeff, active, union)
                audit, arms = interval(padded, raw['final'], shapes)
                # Frozen comparators only. Neither can replace a local veto.
                rows = clean_rows(len(padded)-4, centers, len(coeff[0])//2+2)
                outside = [identify(padded[:, ch:ch+4], rows)[0] for ch in ACTIVE]
                arms.update(joint=base, raw=raw,
                            stable=refit(padded, cov, frozen, union, units, coeff, shapes)['stable'],
                            witness_subset=refit(padded, cov, outside, union, units, coeff, shapes)['subset'])
                forecasts.append(dict(voltage=sha256(padded).hexdigest(), budget=budget,
                                      audit=audit, arms=arms))
            out.append(forecasts)
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'independent_eval', 'candidate_trace'} & sys.modules.keys() or any(
            name.endswith('_controls') for name in sys.modules):
        raise RuntimeError('evaluation code loaded in fitting process')
    return out


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
