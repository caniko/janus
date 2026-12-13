"""Opt-in, read-only voltage inspection of one published NWB. Not a Gate A substitute."""
import argparse
from collections import OrderedDict
from hashlib import sha256
from io import RawIOBase
import json
from pathlib import Path

import numpy as np

from gensort.readers import NWB


DOI = '10.48324/dandi.000115/0.210914.1732'
ASSET = '5c57cd15-b351-4f44-969c-65680c3753ef'
PATH = 'sub-montague/sub-montague_ses-montague-04_behavior+ecephys.nwb'
URL = 'https://dandiarchive.s3.amazonaws.com/blobs/eaf/570/eaf570e1-f94a-4e8d-b36d-5e6985636dd0'
SIZE = 147712111445
ETAG = '9309cd36c7abf8aa14837de559578d24-2202'
SERIES = '/acquisition/e-series'
CHANNELS = ('0', '1', '2', '3')
FRAMES = 300_000  # [0, 10 s); read one extra timestamp to verify the right boundary.
MAX_STEP = 1.5 / 30_000
PAGE = 256 * 1024
CACHE_PAGES = 32
BUDGET = 16 * 1024**2


class _Asset(RawIOBase):
    """One single-worker handle, one fixed version/ETag. No shared or persistent cache."""
    def __init__(self, session):
        self.session = session
        self.pages = OrderedDict()
        self.pos = self.fetched = self.hits = self.reserved = 0

    def close(self):
        self.pages.clear()
        super().close()

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        position = (0, self.pos, SIZE)[whence] + offset
        if position < 0:
            raise ValueError('negative offset')
        self.pos = position
        return position

    def _page(self, start):
        if start in self.pages:
            self.hits += 1
            self.pages.move_to_end(start)
            return self.pages[start]
        stop = min(start + PAGE, SIZE)
        size = stop - start
        if self.reserved + size > BUDGET:
            raise OSError('NWB network budget exhausted')
        self.reserved += size
        headers = {'If-Match': f'"{ETAG}"', 'Range': f'bytes={start}-{stop-1}', 'Accept-Encoding': 'identity'}
        with self.session.get(URL, headers=headers, stream=True, timeout=12, allow_redirects=False) as r:
            if (r.status_code != 206 or r.headers.get('ETag') != headers['If-Match']
                    or r.headers.get('Content-Range') != f'bytes {start}-{stop-1}/{SIZE}'
                    or r.headers.get('Content-Length') != str(size)
                    or r.headers.get('Content-Encoding', 'identity') != 'identity'):
                raise OSError(f'expected pinned partial NWB response, got HTTP {r.status_code}')
            data = r.raw.read(size)
            self.fetched += len(data)
            if len(data) != size:
                raise OSError('truncated NWB range')
        if len(self.pages) == CACHE_PAGES:
            self.pages.popitem(last=False)
        self.pages[start] = data
        return data

    def readinto(self, buffer):
        self._checkClosed()
        done = 0
        while done < len(buffer) and self.pos < SIZE:
            offset = self.pos % PAGE
            page = self._page(self.pos - offset)
            n = min(len(page) - offset, len(buffer) - done)
            buffer[done:done+n] = memoryview(page)[offset:offset+n]
            done += n
            self.pos += n
        return done


def inspect(session, output):
    with _Asset(session) as stream, NWB(stream, SERIES, role='raw', max_step_s=MAX_STEP,
                                       prefix_frames=FRAMES+1) as reader:
        if reader.intervals != {'0': (0, FRAMES+1)}:
            raise ValueError('clock gap or reset within selected ten seconds')
        block = reader.read('0', 0, FRAMES, CHANNELS)
        if block.group_ids != ('0',)*4 or reader.channel_ids[:4] != CHANNELS or reader.rows[:4] != (0, 1, 2, 3):
            raise ValueError('unexpected tetrode mapping')
        shape, chunks = reader.data.shape, reader.data.chunks
    # Inspect detached data only. Preserve the explicit clock, including its endpoint halo.
    t = block.clock.timestamps
    dt = np.diff(t)
    if t[-1] - t[0] != 10. or not block.valid.all():
        raise ValueError('incomplete clip')
    uv = block.voltage()
    if not np.array_equal(uv, block.raw):  # published conversion 1e-6 V/count, no channel factor or offset
        raise ValueError('unexpected NWB voltage conversion')
    np.savez(output/'clip.npz', counts=block.raw, seconds_with_endpoint=t)
    center = np.median(uv, axis=0)
    uv -= center
    report = dict(
        scope='supplemental only; no NCS waiver, fit, accuracy estimate or gate decision',
        source=dict(citation='Gillespie et al. (2021)', doi=DOI, license='CC-BY-4.0', access='public',
                    asset=ASSET, path=PATH, size=SIZE, dandi_etag=ETAG, verified_s3_etag=ETAG,
                    series=SERIES, shape=shape, chunks=chunks, role=reader.role, filtering=reader.filtering),
        transport=dict(fetched_bytes=stream.fetched, hits=stream.hits, page_bytes=PAGE,
                       cache_pages=CACHE_PAGES, budget_bytes=BUDGET, disk_cache_bytes=0, retries=0),
        clock=dict(reference=block.clock.clock_id, start_s=float(t[0]), stop_exclusive_s=float(t[-1]),
                   frames=FRAMES, max_step_s=MAX_STEP, min_dt_s=float(dt.min()), max_dt_s=float(dt.max()),
                   gaps=0, resets=0, resampled=False),
        electrodes=block.channel_ids, groups=block.group_ids, rows=reader.rows[:4],
        gain_uv=block.gain_uv, offset_uv=block.offset_uv, dtype=block.raw.dtype.str,
        median_uv=center.tolist(), mad_uv=np.median(abs(uv), axis=0).tolist(),
        centered_lag1_moment_uv2=(uv[:-1].T @ uv[1:] / (FRAMES-1)).tolist(),
        sha256_scope='C-order selected arrays only; whole object not verified',
        counts_sha256=sha256(block.raw).hexdigest(), seconds_with_endpoint_sha256=sha256(t).hexdigest())
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    import requests
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=False)
    with requests.Session() as session:
        session.trust_env = False  # public asset only; do not attach local credentials
        inspect(session, directory)
