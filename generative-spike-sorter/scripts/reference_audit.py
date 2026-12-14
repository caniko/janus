"""DANDI 002092: can a shared reference predict held spike-band voltage?

A voltage contrast, not an artifact label, unit assignment or sorter change.
Stage once, then replay without network access or event annotations.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import requests

import dandi_supplement as transport
from gensort.contracts import Block, Clock
from gensort.inference.wideband import spike_band


PROTOCOL = Path('verification/reference_audit_protocol.json')
CHANNELS = ('WB01', 'WB02', 'WB09', 'WB17')
GROUPS = ('reference', 'IL', 'PL', 'dCA1')
FRAMES = 131072
RATE = 40000
LAG = 4
SHIFT = 2000  # 100 ms on the 20 kHz analysis grid


def acquire(f):
    table = f['general/extracellular_ephys/electrodes']
    hz = f['scratch/source_timestamp_frequency_hz'][()].item()
    clocks, gains, offsets, sources = [], [], [], []
    for key, group in zip(CHANNELS, GROUPS, strict=True):
        g = f['acquisition'][key]
        row, = g['electrodes'][:]
        d = g['data']
        if (table['group_name'].asstr()[row] != group or table['plexon_channel_number'][row] != int(key[2:])
                or d.dtype != np.int16 or d.attrs['unit'] != 'volts' or 'channel_conversion' in g
                or g['starting_time'].attrs['rate'] != RATE or 'timestamps' in g):
            raise ValueError(f'unexpected acquisition metadata for {key}')
        fragments = f['scratch/source_fragments_'+key]
        if fragments.shape != (1, 3) or hz <= 0:
            raise ValueError(f'not a single timed fragment for {key}')
        tick, n, position = map(int, fragments[0])
        if position != 0 or d.shape != (n,) or n < 3*FRAMES:
            raise ValueError(f'unusable fragment for {key}')
        clocks.append((tick, n, float(g['starting_time'][()])))
        gains.append(float(d.attrs['conversion'])*1e6)
        offsets.append(float(d.attrs['offset'])*1e6)
        sources.append(d)
    if len(set(clocks)) != 1:
        raise ValueError('incompatible channel clocks')
    tick, n, start = clocks[0]
    starts = [0, FRAMES, (n//FRAMES-1)*FRAMES]
    x = np.empty((3, FRAMES, len(CHANNELS)), dtype=np.int16)
    for j, d in enumerate(sources):
        for i, a in enumerate(starts):
            x[i, :, j] = d[a:a+FRAMES]
    return x, dict(tick=tick, tick_hz=hz, n=n, start_s=start, starts=starts,
                   gain_uv=gains, offset_uv=offsets, counts_sha256=sha256(x).hexdigest())


def stage(directory, assets):
    directory.mkdir()
    transport.PAGE = 65536
    transport.BUDGET = 12*1024**2
    with requests.Session() as session:
        session.trust_env = False
        for asset in assets:
            transport.URL = asset['url']
            transport.SIZE = asset['size']
            transport.ETAG = asset['etag']
            with transport._Asset(session) as reader, h5py.File(reader, 'r') as f:
                x, meta = acquire(f)
            aid = asset['asset_id']
            with (directory / (aid+'.npy')).open('xb') as out:
                np.save(out, x, allow_pickle=False)
            print(json.dumps(dict(asset=aid, fetched=reader.fetched, **meta), allow_nan=False), flush=True)


def grid(counts, start, meta):
    clock = Clock('single', 'plexon', meta['n'], meta['start_s'], RATE)
    block = Block(clock, start, CHANNELS, GROUPS, counts, np.ones_like(counts, bool),
                  tuple(meta['gain_uv']), tuple(meta['offset_uv']))
    return spike_band(block).raw


def aligned(y, delay):
    # Positive delay means that the reference precedes the target.
    return y[SHIFT+LAG-delay:len(y)-LAG-delay, 0]


def coefficient(y, shift):
    target = y[SHIFT+LAG:-LAG, 1:]
    best = np.full(target.shape[1], -np.inf)
    gain = np.zeros_like(best)
    lag = np.zeros(best.shape, dtype=int)
    for delta in sorted(range(-LAG, LAG+1), key=lambda d: (abs(d), d)):
        ref = aligned(y, shift+delta)
        power = ref @ ref
        if power == 0:
            continue
        cross = ref @ target
        reduction = cross**2/power
        better = reduction > best
        gain[better] = cross[better]/power
        lag[better] = delta
        best[better] = reduction[better]
    return gain, lag+shift


def evaluate(y, models):
    target = y[SHIFT+LAG:-LAG, 1:]
    power = np.sum(target**2, axis=0)
    if not np.all(power > 0):
        raise ValueError('undefined voltage ratio on a flat contact')
    out = {'rms_uv': np.sqrt(power/len(target)).tolist(), 'frames': len(target)}
    for name, (gains, delays) in models.items():
        ratios = []
        for i, (gain, delay) in enumerate(zip(gains, delays, strict=True)):
            err = target[:, i] - gain*aligned(y, delay)
            ratios.append(float((err @ err)/power[i]))
        out[name] = ratios
    return out


def replay(directory, assets):
    rows = [json.loads(line) for line in (directory/'index.jsonl').read_text().splitlines()]
    if [m['asset'] for m in rows] != [p['asset_id'] for p in assets]:
        raise ValueError('incomplete or reordered cohort')
    for meta in rows:
        x = np.load(directory/(meta['asset']+'.npy'), allow_pickle=False)
        if (x.shape != (3, FRAMES, len(CHANNELS)) or x.dtype != np.int16
                or sha256(x).hexdigest() != meta['counts_sha256']):
            raise ValueError('bad acquisition digest or format')
        fit, near, late = (grid(a, pos, meta) for a, pos in zip(x, meta['starts'], strict=True))
        models = {'unit': (np.ones(3), np.zeros(3, dtype=int)),
                  'fit': coefficient(fit, 0), 'shifted': coefficient(fit, SHIFT)}
        params = {name: dict(gain=g.tolist(), delay=d.tolist()) for name, (g, d) in models.items()}
        rails = np.count_nonzero((x == -32768) | (x == 32767), axis=1)
        print(json.dumps(dict(asset=meta['asset'], rails=rails.tolist(), models=params,
                              near=evaluate(near, models), late=evaluate(late, models)),
                         allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    mode, folder = sys.argv[1:]
    protocol = json.loads(PROTOCOL.read_bytes())
    {'stage': stage, 'replay': replay}[mode](Path(folder), protocol['assets'])
