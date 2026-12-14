"""Voltage-only leave-one-out reference audit. Input: pinned int16 NPY arrays."""
from hashlib import sha256
import json
import sys

import numpy as np

from gensort.contracts import Block, Clock
from gensort.inference.wideband import spike_band


FRAMES = 900000
HZ = 15000
LAG = 3
CONTROL = HZ // 10
PAD = CONTROL + LAG


def blocks(key, source, first, count):
    path, digest = source
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if (data.dtype != np.int16 or data.ndim != 2 or len(data) != count * FRAMES
            or data.shape[1] < 2 or sha256(data).hexdigest() != digest):
        raise ValueError('voltage mismatch')
    n = data.shape[1]
    for i, x in enumerate(np.split(data, count), first):
        clock = Clock(f'{key}-{i}', 'adc', FRAMES, i * 30., HZ * 2)
        block = Block(clock, 0, tuple(map(str, range(n))), ('probe',) * n, x,
                      np.ones_like(x, bool), (1e6,) * n, (0.,) * n)
        yield spike_band(block)


def other_contacts(y):
    total = y.sum(axis=1)
    for site, target in enumerate(y.T):
        yield site, (total - target) / (y.shape[1] - 1)


def calibrate(y):
    # Positive delay means that the leave-one-out mean leads the contact.
    taps = []
    for site, ref in other_contacts(y):
        target = y[PAD:-LAG, site]
        best, tap = -1., None
        for lag in sorted(range(-LAG, LAG + 1), key=lambda k: (abs(k), k)):
            x = ref[PAD - lag:len(y) - LAG - lag]
            power = x @ x
            if power > 0:
                cross = x @ target
                reduction = cross**2 / power
                if reduction > best:
                    best, tap = reduction, (float(cross / power), lag)
        taps.append(tap)
    return taps


def views(y, taps):
    target = y[PAD:-LAG]
    yield 'raw', target
    for name, shift in [('fit', 0), ('delayed', CONTROL)]:
        residual = target.copy()
        for (site, ref), tap in zip(other_contacts(y), taps, strict=True):
            if tap is not None:
                gain, lag = tap
                start = PAD - lag - shift
                residual[:, site] -= gain * ref[start:start + len(target)]
        yield name, residual


def measure(x):
    return dict(sha256=sha256(x).hexdigest(), frames=len(x),
                rms=np.sqrt(np.einsum('ij,ij->j', x, x) / len(x)).tolist())


def forecast(key, sources):
    cal, held = sources
    first, = blocks(key, cal, 0, 1)
    taps = calibrate(first.raw)
    del first
    windows = [{arm: measure(x) for arm, x in views(block.raw, taps)}
               for block in blocks(key, held, 1, 2)]
    return dict(sources=sources, taps=taps, windows=windows)


if __name__ == '__main__':
    for key, sources in json.load(sys.stdin).items():
        row = forecast(key, sources)
        if {'gensort.synthetic', 'gensort.evaluation', 'gensort.legacy_v1',
            'gensort.reference_scores', 'paired_rejection'} & sys.modules.keys():
            raise RuntimeError('evaluation code loaded in voltage-only worker')
        print(json.dumps(dict(key=key, **row), sort_keys=True, allow_nan=False), flush=True)
