"""Range-only voltage and contact order from the 32-contact SpikeForest paired Kampff array."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import h5py
import numpy as np
import requests
import dandi_supplement as source


TARGET = Path('runs/kampff-60.npz')


def fetch():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    source.URL = 'https://dandiarchive.s3.amazonaws.com/blobs/501/653/501653a9-7501-4272-b757-073e5dc54351'
    source.ETAG = 'b955a514974e6c325d9d288eb975ab2d-16'
    source.SIZE = 1070072168
    source.PAGE = 2**21
    source.BUDGET = 160*2**20
    start = perf_counter()
    with requests.Session() as s:
        s.trust_env = False
        with source._Asset(s) as reader,h5py.File(reader,'r') as f:
            g = f['acquisition/ElectricalSeries']
            d = g['data']
            if (g['starting_time'][()]!=0 or g['starting_time'].attrs['rate']!=30000 or d.attrs['unit']!='volts'
                    or 'channel_conversion' in g or not np.array_equal(g['electrodes'][:],np.arange(32))):
                raise ValueError('unexpected acquisition mapping')
            positions = np.column_stack([f['general/extracellular_ephys/electrodes/'+k][:] for k in ('x','y','z')])
            raw = d[:1800000,:]
            metadata = dict(asset='dfa4d7a6-ae91-4291-afb0-3212d52522e8',dandiset='000618 draft',license='CC-BY-4.0',
                            source=source.URL,etag=source.ETAG,budget=source.BUDGET,fetched_bytes=reader.fetched,
                            voltage_sha256=sha256(raw).hexdigest(),gain=float(d.attrs['conversion'])*1e6,
                            offset=float(d.attrs['offset'])*1e6,positions=positions.tolist(),fetch_s=perf_counter()-start)
    with TARGET.open('xb') as f:
        np.savez(f,counts=raw,metadata=json.dumps(metadata))
    print(json.dumps(metadata))


if __name__=='__main__':
    fetch()
