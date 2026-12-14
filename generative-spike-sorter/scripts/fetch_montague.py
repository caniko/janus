"""Bounded pinned DANDI 000115 read. Keep counts and source timestamps, not NWB labels."""
import argparse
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
FOLLOWING = Path('runs/montague-60-120.npz')


def fetch(*, following=False):
    target = FOLLOWING if following else TARGET
    first = FRAMES if following else 0
    stop = first+FRAMES
    if target.exists():
        raise FileExistsError(target)
    source.BUDGET = 128*1024**2
    source.CACHE_PAGES = 256
    start = perf_counter()
    with requests.Session() as session:
        session.trust_env = False
        with source._Asset(session) as stream, NWB(stream,source.SERIES,role='raw',max_step_s=source.MAX_STEP,
                                                 prefix_frames=stop+1) as reader:
            if reader.intervals!={'0':(0,stop+1)}:
                raise ValueError('clock discontinuity')
            ids = reader.channel_ids[:8]
            b = reader.read('0',first,stop,ids)
            if (len(set(b.group_ids))!=2 or len(set(b.group_ids[:4]))!=1 or len(set(b.group_ids[4:]))!=1
                    or not b.valid.all()):
                raise ValueError('expected two complete adjacent tetrodes')
            metadata = dict(doi=source.DOI,asset=source.ASSET,path=source.PATH,series=source.SERIES,etag=source.ETAG,
                            size=source.SIZE,license='CC-BY-4.0',citation='Gillespie et al. (2021)',
                            rows=reader.rows[:8],channels=ids,groups=b.group_ids,gain=b.gain_uv,offset=b.offset_uv,
                            first_frame=first,frames=FRAMES,filtering=reader.filtering,
                            bytes=stream.fetched,budget=source.BUDGET)
    # Keep the right endpoint, not the preceding sample used for interpolation.
    t = b.clock.timestamps[first-b.clock.timestamp_start:]
    drift = np.max(abs(t-t[0]-np.arange(len(t))/30000))
    if drift>0.5/30000:
        raise ValueError('not representable on nominal grid within half a sample')
    metadata.update(max_clock_error_s=float(drift),start_s=float(t[0]),end_s=float(t[-1]),
                    counts_sha256=sha256(b.raw).hexdigest(),timestamps_sha256=sha256(t).hexdigest(),
                    fetch_s=perf_counter()-start)
    with target.open('xb') as f:
        np.savez(f,counts=b.raw,times=t,metadata=json.dumps(metadata))
    print(json.dumps(metadata))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--following',action='store_true',help='fetch [60,120) seconds instead of [0,60)')
    fetch(following=parser.parse_args().following)
