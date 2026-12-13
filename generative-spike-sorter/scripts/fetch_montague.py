"""Bounded pinned DANDI 000115 read. Keep counts and source timestamps, not NWB labels."""
from hashlib import sha256
from pathlib import Path
import json
from time import perf_counter
import requests
import numpy as np
import dandi_supplement as source
from gensort.readers import NWB


FRAMES = 1_800_000
TARGET = Path('runs/montague-60.npz')


def fetch():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    source.BUDGET = 128*1024**2
    source.CACHE_PAGES = 256
    start = perf_counter()
    with requests.Session() as session:
        session.trust_env = False
        with source._Asset(session) as stream, NWB(stream,source.SERIES,role='raw',max_step_s=source.MAX_STEP,
                                                 prefix_frames=FRAMES+1) as reader:
            if reader.intervals!={'0':(0,FRAMES+1)}:
                raise ValueError('clock discontinuity')
            ids = reader.channel_ids[:8]
            b = reader.read('0',0,FRAMES,ids)
            if (len(set(b.group_ids))!=2 or len(set(b.group_ids[:4]))!=1 or len(set(b.group_ids[4:]))!=1
                    or not b.valid.all()):
                raise ValueError('expected two complete adjacent tetrodes')
            metadata = dict(doi=source.DOI,asset=source.ASSET,path=source.PATH,series=source.SERIES,etag=source.ETAG,
                            size=source.SIZE,license='CC-BY-4.0',citation='Gillespie et al. (2021)',
                            rows=reader.rows[:8],channels=ids,groups=b.group_ids,gain=b.gain_uv,offset=b.offset_uv,
                            frames=FRAMES,filtering=reader.filtering,bytes=stream.fetched,budget=source.BUDGET)
    t = b.clock.timestamps
    drift = np.max(abs(t-t[0]-np.arange(len(t))/30000))
    if drift>0.5/30000:
        raise ValueError('not representable on nominal grid within half a sample')
    metadata.update(max_clock_error_s=float(drift),start_s=float(t[0]),end_s=float(t[-1]),
                    counts_sha256=sha256(b.raw).hexdigest(),timestamps_sha256=sha256(t).hexdigest(),
                    fetch_s=perf_counter()-start)
    with TARGET.open('xb') as f:
        np.savez(f,counts=b.raw,times=t,metadata=json.dumps(metadata))
    print(json.dumps(metadata))


if __name__=='__main__':
    fetch()
