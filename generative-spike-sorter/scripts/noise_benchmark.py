"""Frozen P2-05 development comparison. No labels or injected times passed to fit_noise."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import lfilter
import torch

from gensort.objective import Noise, fit_noise
from gensort.readers import NCS


def screen(train, held):
    center = np.median(train,axis=0)
    x = train-center
    delta = np.diff(x,axis=0,prepend=x[:1])
    reject = np.zeros(len(x),bool)
    for z in (x,delta):
        reject |= (abs(z) > 5*np.median(abs(z),axis=0)/.67448975).any(axis=1)
    clean = ~maximum_filter1d(reject,81)
    y = torch.from_numpy(held-center)
    null = torch.zeros_like(y)
    valid = np.ones(y.shape,bool)
    result = dict(physical_rms_uv=np.sqrt(np.mean((held-center)**2,axis=0)).tolist())
    for order in (0,4):
        try:
            noise, rows = fit_noise(x,np.ones_like(x,bool),clean,order=order)
        except ValueError as exc:
            result[str(order)] = {'rejected':str(exc)}
            continue
        d = len(noise.phi)
        summary = dict(training_rows=rows, condition=float(np.linalg.cond(noise.covariance)),
                       phi=noise.phi.tolist(),covariance_uv2=noise.covariance.tolist(),nll_per_scalar={})
        for label,width in [('diagonal',1),('block',d//2),('full',d)]:
            group = np.arange(d)//width
            cov = noise.covariance*(group[:,None]==group)
            objective = Noise(noise.coordinates,noise.phi,cov).condition(valid)
            summary['nll_per_scalar'][label] = float(objective.loss(y,null))/objective.scored
        summary['screen'] = objective.diagnostics(y)
        summary['white_sha256'] = sha256(next(objective.whiten(y)).contiguous().numpy()).hexdigest()
        result[str(order)] = summary
    return result


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(72511)
    u = rng.normal(size=(50000,8)) + .7*rng.normal(size=(50000,1))
    y = lfilter([1.],[1.,-.6,.15],u,axis=0)
    good = screen(y[:25000],y[25000:])
    delayed = y.copy()
    delayed[1:,4] += .9*u[:-1,1]
    bad = screen(delayed[:25000],delayed[25000:])
    with NCS(sorted(Path('data/gate_a/ncs').glob('CSC*.ncs')),clock_id='gin-574',group_id='CSC') as r:
        training = r.read('0',0,160000,r.channel_ids).voltage()
        held = r.read('0',160000,320000,r.channel_ids).voltage()
    real = screen(training,held)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    losses = good['4']['nll_per_scalar']
    passed = (good['4']['screen']['status']=='adequate_development_only'
              and bad['4']['screen']['status']=='noise_model_inadequate'
              and losses['full'] < min(losses['diagonal'],losses['block'],good['0']['nll_per_scalar']['full']))
    print(json.dumps(dict(passed=passed,stationary=good,lagged_shared=bad,gin=real,
        protocol='Seed 72511. One 8-coordinate synthetic domain, two groups of 4. GIN: first segment 5s train / next 5s withheld; blocks of two are numerical ablations only. Exclude +/-40 around >5 MAD-sigma voltage or difference. h=8; p=4 vs 0; ridge 1e-6; shrink .02; root margin .001. Screen lags 0:8, error .08, variance deviation .2, half-block Welch bands deviation .5. No probabilities.'),allow_nan=False))


if __name__ == '__main__':
    main()
