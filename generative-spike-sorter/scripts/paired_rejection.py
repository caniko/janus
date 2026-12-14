"""Evaluator only. Test whether a frozen contrast removes paired spike-locked voltage."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from paired_contrasts import HZ, PAD, blocks, measure, views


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


def score(row, times):
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError('invalid reference clock')
    delta = shifts()
    waves = {name: [] for name in ('raw', 'fit', 'delayed')}
    scales = {name: [] for name in waves}
    counts = []
    held = blocks(row['key'], row['sources'][1], 1, 2)
    for j, (block, checks) in enumerate(zip(held, row['windows'], strict=True)):
        t = times - block.clock.origin_s
        use = t[(t >= .4) & (t < 29.6)]
        counts.append([len(use), int(np.count_nonzero((t >= 0) & (t < 30)))])
        centers = np.floor(use * HZ + .5).astype(int) - block.start - PAD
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
    first, second, seal, labels, label_digest = sys.argv[1:]
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes() or sha256(data).hexdigest() != seal:
        raise ValueError('unsealed forecasts')
    payload = Path(labels).read_bytes()
    if sha256(payload).hexdigest() != label_digest:
        raise ValueError('label digest mismatch')
    reference = json.loads(payload)
    rows = list(map(json.loads, data.splitlines()))
    if [r['key'] for r in rows] != sorted(reference):
        raise ValueError('missing or reordered sessions')
    for row in rows:
        item = reference[row['key']]
        if item['seal'] != seal or item['sources'] != row['sources']:
            raise ValueError('wrong recording or seal')
        out = score(row, np.asarray(item['seconds']))
        print(json.dumps(dict(key=row['key'], **out), sort_keys=True, allow_nan=False), flush=True)
