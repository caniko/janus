"""Stream only the registered extracellular slice and coordinates. No NWB download."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import h5py
import numpy as np
import requests


class Ranges(io.RawIOBase):
    """HDF5 file-object backend. No read-ahead, fallback GET or page cache."""
    def __init__(self, session, row):
        self.session, self.row, self.pos = session, row, 0

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.row['size'])[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buf):
        size = self.row['size']
        n = min(len(buf), size - self.pos)
        if n <= 0:
            return 0
        interval = f'{self.pos}-{self.pos+n-1}'
        headers = {'Range': 'bytes=' + interval, 'If-Match': '"' + self.row['etag'] + '"',
                   'Accept-Encoding': 'identity'}
        with self.session.get(self.row['url'], headers=headers, stream=True, timeout=90) as r:
            if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {interval}/{size}':
                raise IOError(f'expected exact range {interval}, HTTP {r.status_code}')
            if r.raw.readinto(buf) != n:
                raise IOError('short range')
        self.pos += n
        return n


def export(session, row, folder):
    key = row['key']
    if not re.fullmatch('[a-zA-Z0-9_-]+', key):
        raise ValueError('invalid recording key')
    fs, channels = row['sample_rate_hz'], row['channels']
    start, stop = row['slice']
    if start != 0 or stop != 30*fs or row['dtype'] != '<i2':
        raise ValueError('expected first 30 s of int16')
    with Ranges(session, row) as source, h5py.File(source, 'r') as f:
        data = f['acquisition/ElectricalSeries/data']
        if (data.dtype != np.dtype('<i2') or data.shape[1:] != (channels,)
                or data.shape[0] < stop or data.attrs['conversion']*1e6 != row['conversion_uv']
                or data.attrs['offset']*1e6 != row['offset_uv']):
            raise ValueError(f'{key}: wrong acquisition')
        table = f['general/extracellular_ephys/electrodes']
        xyz = np.column_stack([table[c][:] for c in 'xyz']).astype('<f8', copy=False)
        if (xyz.shape != (channels, 3) or not np.isfinite(xyz).all()
                or sha256(xyz).hexdigest() != row['xyz_sha256']):
            raise ValueError(f'{key}: wrong electrode coordinates')
        raw = data[:stop]
    if sha256(raw).hexdigest() != row['source_sha256']:
        raise ValueError(f'{key}: voltage SHA-256 mismatch')
    # C order: all contacts at t=0, then t=1, ...; xyz triplets in ADC order.
    raw.tofile(folder / (key + '.bin'))
    xyz.tofile(folder / (key + '.xyz'))
    np.savetxt(folder / (key + '.csv'), np.column_stack([np.arange(channels), xyz]),
               header='channel_zero_based,x_um,y_um,z_um', delimiter=',', comments='')
    print(key, row['source_sha256'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('opened_16_manifest.json'))
    parser.add_argument('--out', type=Path, default=Path('voltage'))
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_bytes())
    if not rows or len({r['key'] for r in rows}) != len(rows):
        raise ValueError('empty or repeated manifest key')
    args.out.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for row in rows:
            export(session, row, args.out)
    # This file is the batch entry point. Do not copy URLs or NWB files to the runner.
    fields = ('key', 'sample_rate_hz', 'channels', 'source_sha256', 'xyz_sha256')
    (args.out / 'batch.json').write_text(json.dumps([{k: r[k] for k in fields} for r in rows]),
                                         encoding='utf-8')


if __name__ == '__main__':
    main()
