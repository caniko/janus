"""One predeclared m57 slice. Never read NWB Units in the voltage or prediction jobs."""
from hashlib import file_digest,sha256
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from frozen_comparison import predict, OPTIONS, version
from gensort.contracts import Block,Clock
from gensort.inference.wideband import spike_band
from real_qualification import metrics


NWB = Path('runs/english-m57.nwb')
DIGEST = '10402a9201efafffbaea512dc2e2fecf0620f7d6809160d6b3c81800a4cb81e2'
COUNTS = Path('runs/m57-acquisition.npy')
FS = 30000.
FRAMES = 900000


def checked_nwb():
    with NWB.open('rb') as src:
        if file_digest(src,'sha256').hexdigest()!=DIGEST:
            raise ValueError('unexpected m57 input')
    return h5py.File(NWB,'r')


def stage():
    with checked_nwb() as src:
        series = src['acquisition/ElectricalSeries']
        data = series['data']
        if (series['starting_time'][()]!=0 or series['starting_time'].attrs['rate']!=FS
                or data.shape!=(6057630,32) or data.attrs['unit']!='volts'
                or data.attrs['conversion']!=1. or data.attrs['offset']!=0.
                or 'channel_conversion' in series or not np.array_equal(series['electrodes'][:],np.arange(32))):
            raise ValueError('unexpected acquisition clock, electrodes or scaling')
        counts = data[:FRAMES]
    with COUNTS.open('xb') as f:
        np.save(f,counts,allow_pickle=False)
    return dict(file_sha256=DIGEST,raw_sha256=sha256(counts).hexdigest(),frames=FRAMES,fs=FS)


def predictions(raw_digest):
    # Input contains only the recorded array. Logical depth neighborhoods are
    # not a claim that the English probe consists of physical tetrodes.
    raw = np.load(COUNTS,mmap_mode='r',allow_pickle=False)
    if raw.shape!=(FRAMES,32) or sha256(raw).hexdigest()!=raw_digest:
        raise ValueError('acquisition mismatch')
    b = Block(Clock('m57','adc',FRAMES,0.,FS),0,tuple(map(str,range(32))),
              tuple(str(i//4) for i in range(32)),raw,np.ones_like(raw,bool),(1e6,)*32,(0.,)*32)
    prediction = predict(spike_band(b))
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    return dict(raw_sha256=raw_digest,results=prediction,options=OPTIONS,
                versions={k:version(k) for k in ('numpy','torch','isosplit5','spikeinterface','mountainsort5')})


def evaluate(first,second,expected):
    a,b = first.read_bytes(),second.read_bytes()
    if a!=b or sha256(a).hexdigest()!=expected:
        raise ValueError('prediction seal or replay mismatch')
    record = json.loads(a)
    row = record['results']
    fs = row['rate']
    lo,hi = row['start'],row['start']+row['frames']
    ref = {}
    with checked_nwb() as src:
        if record['raw_sha256']!=sha256(src['acquisition/ElectricalSeries/data'][:FRAMES]).hexdigest():
            raise ValueError('predictions belong to another acquisition')
        units = src['units']
        cuts = np.r_[0,units['spike_times_index'][:].astype(int)]
        for i,k in enumerate(units['id'][:]):
            times = units['spike_times'][cuts[i]:cuts[i+1]]*fs
            if not np.isfinite(times).all() or np.any(np.diff(times)<0):
                raise ValueError('invalid reference clock')
            ref[str(k)] = times[(times>=lo)&(times<hi)].tolist()
    row['reference_counts'] = {k:len(v) for k,v in ref.items()}
    for key in ('explicit','mountainsort5'):
        pred = row[key]
        scores = metrics(ref,pred,fs) if any(ref.values()) else None
        row[key] = dict(trains=len(pred),events=sum(map(len,pred.values())),
                        scores=None if scores is None else {k:scores[k] for k in ('tp','fn','mapping','missed',
                        'mapped_events','mapped_precision','recall','mapped_f1','median_us','per_unit_f1')})
    return record


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    match sys.argv[1:]:
        case ['stage']:
            out = stage()
        case ['predict',digest]:
            out = predictions(digest)
        case ['score',first,second,digest]:
            out = evaluate(Path(first),Path(second),digest)
        case _:
            raise SystemExit('stage | predict RAW_SHA256 | score FIRST SECOND PREDICTION_SHA256')
    print(json.dumps(out,allow_nan=False))
