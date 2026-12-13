"""Development controls for continuous response, correlated noise and discrete contrast."""
import json

import numpy as np
import torch
from scipy.signal import find_peaks, lfilter

from gensort.inference.mixing import screen
from long_mixing import RATE, observer
from train_mixing import rows


def signals(seed, kind):
    rng = np.random.default_rng(seed)
    pulse = np.exp(-.5*(np.arange(-7, 8)/1.4)**2)
    for _ in range(3):
        y = rng.normal(size=(60000, 8))
        common = lfilter([1.], [1., -.6], rng.normal(size=(len(y), 4)), axis=0)
        y[:, :4] += common
        y[:, 4:] += common
        if kind != 'noise':
            for i, t in enumerate(range(80, len(y)-160, 300)):
                side = rng.choice([-1., 1.])
                theta = side*rng.uniform(.15, .85)
                if kind == 'drift':
                    theta = .75*np.sin(i/34.)
                elif kind == 'gain':
                    theta = .3
                x = np.array([-np.cos(theta), np.sin(theta), 0., 0.])
                z = x.copy()
                if kind in ('mixture', 'uncoupled'):
                    z[1] = side if kind == 'mixture' else rng.choice([-1., 1.])
                y[t-7:t+8] += rng.uniform(30., 45.)*pulse[:, None]*np.r_[x, z]
        yield y


def control(seed, kind):
    blocks = list(signals(seed, kind))
    peaks = [find_peaks(-b[:, 0], height=12., distance=20)[0] for b in blocks]
    clean = np.ones(len(blocks[0]), bool)
    for t in peaks[0]:
        clean[max(0, t-32):t+33] = False
    response, null = observer(blocks, clean)
    pulse = np.exp(-.5*(np.arange(-7, 8)/1.4)**2)
    actual, shifted = [], []
    for x, t, y, z in zip(blocks, peaks, response, null, strict=True):
        t = t[(t >= 15) & (t < len(x)-7)]
        amp = np.linalg.norm(x[t, :4], axis=1)/37.5
        actual.append(rows(t.astype(float), amp, x[:, :4], y, pulse))
        shifted.append(rows(t.astype(float), amp, x[:, :4], z, pulse))
    return dict(seed=seed, base=screen(actual, RATE), continuous=screen(actual, RATE, continuous=True),
                shifted=screen(shifted, RATE, continuous=True))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({kind: [control(seed, kind) for seed in (832019, 841013, 856021, 862019, 877043)]
                      for kind in ('mixture', 'drift', 'gain', 'uncoupled', 'noise')}, allow_nan=False))
