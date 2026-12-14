"""Evaluator only. Test whether a frozen contrast removes paired spike-locked voltage."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.paired_contrasts import FRAMES, HZ, PAD, blocks, measure, views


OFFSETS = np.arange(-15, 16)


def shifts():
    rng = np.random.default_rng(413093)
    delta = rng.integers(375, 3751, (199, 2)) * rng.choice([-1, 1], (199, 2))
    return np.vstack(([0, 0], delta))


def average(x, centers, delta):
    at = centers[:, None] + OFFSETS
    if at.min() + delta.min() < 0 or at.max() + delta.max() >= len(x):
        raise ValueError('incomplete common support')
    return np.stack([x[at + shift].mean(axis=0) for shift in delta])


def cross(a, b):
    return np.einsum('ijk,ijk->ik', a, b) / len(OFFSETS)


def compare(waves, scales):
    # Use raw RMS for both projections: changing the denominator could hide loss.
    a, b = waves['raw']
    scale = np.prod(scales['raw'], axis=0)
    if np.any(scale <= 0):
        raise ValueError('flat target')
    signal = cross(a, b) / scale
    floor = max(0., float(signal[1:].max()))
    supported = signal[0] > floor
    report = dict(raw=signal[0].tolist(), raw_control_max=floor,
                  supported=np.flatnonzero(supported).tolist())
    for arm in ('fit', 'delayed'):
        x, y = waves[arm]
        forward = cross(a, b - y) / scale
        reverse = cross(a - x, b) / scale
        shared = np.minimum(forward, reverse)
        bound = max(0., float(shared[1:].max()))
        loss = supported & (shared[0] > bound)
        residual = cross(x, y)[0] / scale
        relative = np.asarray(scales[arm]) / scales['raw']
        lower = (relative < 1).all(axis=0)
        denom = relative.prod(axis=0)
        report[arm] = dict(forward=forward[0].tolist(), reverse=reverse[0].tolist(),
                           control_max=bound, removed=np.flatnonzero(loss).tolist(),
                           lower_energy=np.flatnonzero(lower).tolist(),
                           residual=residual.tolist(),
                           normalized=[float(v / d) if d > 0 else None
                                       for v, d in zip(residual, denom, strict=True)])
    return report


def _windows(times):
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError('invalid reference clock')
    # An odd 30 kHz tick is an exact half-frame at 15 kHz. Subtracting the
    # block origin in seconds first can move that tie one sample earlier.
    sample = times * (2 * HZ)
    rounded = np.rint(sample)
    if np.any(abs(sample - rounded) > 1e-8):
        raise ValueError('paired timestamps must be on the acquisition grid')
    ticks = rounded.astype(np.int64)
    margin = round(.4 * 2 * HZ)
    for start in (FRAMES, 2 * FRAMES):
        t = ticks - start
        use = t[(t >= margin) & (t < FRAMES - margin)]
        yield (use + 1) // 2, int(np.count_nonzero((t >= 0) & (t < FRAMES)))


def score(row, times):
    delta = shifts()
    waves = {name: [] for name in ('raw', 'fit', 'delayed')}
    scales = {name: [] for name in waves}
    counts = []
    held = blocks(row['key'], row['sources'][1], 1, 2)
    for j, (block, checks, window) in enumerate(zip(held, row['windows'], _windows(times), strict=True)):
        use, count = window
        counts.append([len(use), count])
        centers = use - block.start - PAD
        for name, x in views(block.raw, row['taps']):
            if measure(x) != checks[name]:
                raise ValueError('held contrast does not match voltage-only replay')
            scales[name].append(checks[name]['rms'])
            if len(use):
                waves[name].append(average(x, centers, delta[:, j]))
    if not all(n for n, _ in counts):
        return dict(counts=counts, status='unsupported: empty held train')
    return dict(counts=counts, status='scored', **compare(waves, scales))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('seal', help='SHA-256 of both identical voltage forecasts')
    parser.add_argument('labels', type=Path)
    parser.add_argument('label_digest', help='SHA-256 of the paired train file')
    args = parser.parse_args()
    data = args.first.read_bytes()
    if data != args.second.read_bytes() or sha256(data).hexdigest() != args.seal:
        raise ValueError('unsealed forecasts')
    payload = args.labels.read_bytes()
    if sha256(payload).hexdigest() != args.label_digest:
        raise ValueError('label digest mismatch')
    reference = json.loads(payload)
    rows = list(map(json.loads, data.splitlines()))
    if [r['key'] for r in rows] != sorted(reference):
        raise ValueError('missing or reordered sessions')
    for row in rows:
        item = reference[row['key']]
        if item['seal'] != args.seal or item['sources'] != row['sources']:
            raise ValueError('wrong recording or seal')
        out = score(row, np.asarray(item['seconds']))
        print(json.dumps(dict(key=row['key'], **out), sort_keys=True, allow_nan=False), flush=True)
