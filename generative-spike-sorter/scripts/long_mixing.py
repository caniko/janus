"""Frozen train transport on development voltage. No reference or score files."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from gensort.contracts import Block, Clock, Unit
from gensort.inference import MIN_SUPPORT
from gensort.inference.explicit import background
from gensort.inference.mixing import screen
from gensort.inference.transfer import matched_seeds
from gensort.inference.wideband import spike_band
from gensort.model import fit_coefficients
from gensort.objective import fit_noise
from train_mixing import rows, witness


RATE = 15000.
FRAMES = 900000
ARMS = ('innovation', 'overlap')


def inputs(key, digest):
    info = json.loads(Path('verification/paired_range_protocol.json').read_text())['acquisition'][key]
    seal = json.loads(Path('verification/paired_range_seals.json').read_text())['predictions'][key]
    data = Path(f'runs/{key}-range-1.json').read_bytes()
    if sha256(data).hexdigest() != seal['sha256'][0]:
        raise ValueError('prediction seal mismatch')
    original = json.loads(data)
    blocks = []
    for suffix, n, expected in [('acquisition', 1, info['sha256']), ('long-tail', 2, digest)]:
        raw = np.load(f'runs/{key}-{suffix}.npy', mmap_mode='r', allow_pickle=False)
        if raw.shape != (n*FRAMES, 32) or raw.dtype != np.int16 or sha256(raw).hexdigest() != expected:
            raise ValueError('voltage digest or format mismatch')
        for part in np.split(raw, n):
            clock = Clock(f'{key}-{len(blocks)}', 'adc', FRAMES, 30.*len(blocks), 2*RATE)
            b = Block(clock, 0, tuple(map(str, range(32))), tuple(str(j//4) for j in range(32)),
                      part, np.ones_like(part, bool), (1e6,)*32, (0.,)*32)
            blocks.append(spike_band(b))
    if original['key'] != key or sha256(blocks[0].raw).hexdigest() != seal['voltage']:
        raise ValueError('calibration recording or grid changed')
    return blocks, original['trace']


def banks(train, trains):
    # Use the same competitors for all three banks. No snippet crosses the
    # midpoint. The two estimates share the original sorter and calibration.
    lag = int(.001*RATE)
    middle = len(train.raw)//2
    support, waves = {}, {}
    for uid, times in sorted(trains.items()):
        t = np.floor(np.asarray(times)+.5).astype(int)-train.start
        a = t[(t >= lag) & (t+lag < middle)]
        b = t[(t-lag >= middle) & (t+lag < len(train.raw))]
        support[uid] = [len(a), len(b)]
        if min(len(a), len(b)) < MIN_SUPPORT:
            continue
        waves[uid] = [np.median(train.raw[idx[:, None]+np.arange(-lag, lag+1)], axis=0)
                      for idx in (np.r_[a,b], a, b)]
    return support, waves


def predict(core, waves, noise, bank):
    train = core[0]
    units, coeff = [], []
    for uid, series in waves.items():
        wave = series[bank]
        norm = float(np.linalg.norm(wave))
        units.append(Unit(unit_id=uid, template_version=f'transport-{bank}', baseline_amplitude_uv=norm,
                          reference_grid_id=f'measured_uv:{RATE}Hz:lags=-15:15:no_motion',
                          baseline_status='estimated', calibration_record_id=f'{uid}:{bank}:median_l2',
                          support_channel_ids=train.channel_ids, group_ids=(train.group_ids[0],)))
        coeff.append(fit_coefficients(wave/norm))
    return [matched_seeds(b, units, coeff, noise=noise, calibration=train) for b in core]


def observer(signals, clean):
    # Last four Cholesky innovations condition on the first four contacts.
    valid = np.ones(signals[0].shape, bool)
    noise, _ = fit_noise(signals[0], valid, clean)
    op = noise.condition(valid)
    def response(y):
        return next(op.whiten(torch.from_numpy(y))).numpy()[:, 4:]
    actual = [response(y) for y in signals]
    shifted = [actual[0]]
    for y in signals[1:]:
        other = y.copy()
        other[:, 4:] = np.roll(y[:, 4:], int(.1*RATE), axis=0)
        shifted.append(response(other))
    return actual, shifted


def contrasts(core, parts, observer_pair, uid, wave):
    center = len(wave)//2
    window = wave[center-7:center+8]
    pulse = window[:, np.argmax(np.sum(window**2, axis=0))]
    actual, alone, shifted = [], [], []
    for b, events, y, null in zip(core, parts, *observer_pair, strict=True):
        times = np.array([e.sample_index-b.start for e in events], dtype=float)
        ids = np.array([e.unit_id == uid for e in events], dtype=bool)
        amp = np.array([e.amplitude_rel for e in events if e.unit_id == uid])
        gaps = np.diff(np.r_[-np.inf, times, np.inf])
        isolated = np.minimum(gaps[1:], gaps[:-1])[ids] >= .002*RATE
        sample = rows(times[ids], amp, b.raw, y, pulse)
        actual.append(sample)
        alone.append(tuple(v[isolated] for v in sample))
        shifted.append(rows(times[ids], amp, b.raw, null, pulse))
    return dict(base=screen(actual, RATE), continuous=screen(actual, RATE, continuous=True),
                isolated=screen(alone, RATE, continuous=True), shifted=screen(shifted, RATE, continuous=True))


def audit(blocks, trace, g):
    core = [witness(b, g) for b in blocks]
    train = core[0]
    triggers = trace['innovation']['stages']['trigger'][str(g)]
    clean = background(train, ({'sample_index': t} for t in triggers))
    result = {}
    models = {}
    for arm in ARMS:
        trains = {uid: ts for uid, ts in trace[arm]['stages']['final'].items() if uid.split(':')[1] == str(g)}
        support, waves = banks(train, trains)
        result[arm] = {uid: dict(support=n) for uid, n in support.items()}
        if waves:
            models[arm] = waves
    if not models:
        return result
    noise, _ = fit_noise(train.raw, train.valid, clean)
    # Freeze all event assignments before reading the later observer groups.
    forecasts = {arm: [predict(core, waves, noise, i) for i in range(3)] for arm, waves in models.items()}
    responses = observer([np.column_stack((x.raw, witness(b, g^1).raw)) for b, x in zip(blocks, core)], clean)
    for arm, replicas in forecasts.items():
        for uid, waves in models[arm].items():
            row = result[arm][uid]
            row['times'] = [[[e.sample_index for e in part if e.unit_id == uid] for part in bank]
                            for bank in replicas]
            row.update(contrasts(core, replicas[0], responses, uid, waves[0]))
    return result


def main(key, digest):
    blocks, trace = inputs(key, digest)
    groups = [audit(blocks, trace, g) for g in range(8)]
    report = dict(key=key, groups=groups, windows=[dict(start=b.clock.seconds(b.start), frames=len(b.raw),
                  sha256=sha256(b.raw).hexdigest()) for b in blocks])
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1'} & sys.modules.keys():
        raise RuntimeError('unexpected scoring dependency')
    return report


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(main(*sys.argv[1:]), allow_nan=False))
