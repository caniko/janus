"""Append two acquisition-only windows to the original paired range experiment."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from paired_ranges import ASSETS, FRAMES, opened, transport


def stage_tail(key):
    previous = json.loads(Path('verification/paired_range_protocol.json').read_text())['acquisition'][key]
    path = Path(f'runs/{key}-long-tail.npy')
    if path.exists():
        raise FileExistsError(path)
    with opened(key) as (f, reader):
        transport.BUDGET = 128 * 2**20
        series = f['acquisition/ElectricalSeries']
        data = series['data']
        start = series['starting_time']
        provenance = dict(asset=ASSETS[key][0], session=ASSETS[key][-1], url=transport.URL,
                          size=transport.SIZE, etag=transport.ETAG,
                          depth=f['general/extracellular_ephys/electrodes/y'][:].tolist())
        if (any(previous[k] != v for k, v in provenance.items()) or start[()] != 0
                or start.attrs['rate'] != 30000 or 'timestamps' in series
                or data.attrs['unit'] != 'volts' or data.attrs['conversion'] != 1.
                or data.attrs['offset'] != 0. or 'channel_conversion' in series
                or not np.array_equal(series['electrodes'][:], np.arange(32))
                or data.dtype != np.int16 or data.shape[1:] != (32,) or len(data) < 3 * FRAMES):
            raise ValueError('recording, clock, scaling or channel order changed')
        raw = data[FRAMES:3 * FRAMES]
    with path.open('xb') as f:
        np.save(f, raw, allow_pickle=False)
    return dict(**provenance, frames=[FRAMES, 3 * FRAMES], bytes=reader.fetched,
                sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    print(json.dumps(stage_tail(sys.argv[1]), allow_nan=False))
