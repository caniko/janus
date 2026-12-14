"""Bounded, ETag-pinned English recordings. Stage voltage, predict twice, then score."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import requests
import torch

import dandi_supplement as transport
from candidate_trace import source, cascade, coverage_count
from frozen_comparison import comparator, OPTIONS, version
from gensort.inference.wideband import spike_band, sort_ring
from real_qualification import metrics


ASSETS = {
    'm14': ('d640df3f-a20f-4a2e-96d3-7e439273bc5d','456/dc8/456dc80a-289d-4a9a-a12a-ce6492a90d45',
            571278288,'d561587c351af4717ac6eb7f003d0c61-9','m14_190326_155432'),
    'm113': ('e5844f6e-b5cb-4dd0-8082-89daead209de','7fc/6e7/7fc6e759-5ab7-4b4d-a0c0-5d2a83b930f9',
             617889832,'2d3c7ab41915308b5df84d9c749f8198-10','m113_191125_204935'),
    'm108': ('6864d7f3-08cf-4ae9-bf47-bf29048b7f7b','a4c/525/a4c525eb-8f49-4161-a56a-ca0e99bedfbb',
             1954391704,'38510424d9f39a5b90dcfefce2d273c3-30','m108_191125_163508'),
    'm139': ('24a55043-6f2b-4807-b13c-3285bfb07d9e','4aa/744/4aa744b0-ccda-431b-8491-c5eaba267b49',
             747029080,'4f2ad968bf52d60f02781f04bb65668c-12','m139_200114_195433'),
}
FRAMES = 900000

ARMS = {
    'classic': {},
    'innovation': dict(innovation=True,sparse=True),
    'overlap': dict(innovation=True,sparse=True,neighborhood='overlap'),
}

@contextmanager
def opened(key, *, labels=False):
    # One single-worker transport per command; no shared response or block cache.
    _,blob,transport.SIZE,transport.ETAG,session = ASSETS[key]
    transport.URL = 'https://dandiarchive.s3.amazonaws.com/blobs/'+blob
    transport.PAGE = 262144 if labels else 2**21
    transport.BUDGET = (8 if labels else 96)*2**20
    with requests.Session() as s:
        s.trust_env = False
        with transport._Asset(s) as reader,h5py.File(reader,'r') as f:
            if f['general/session_id'][()].decode()!='paired_english/'+session:
                raise ValueError('unexpected recording')
            yield f,reader


def stage(key):
    path = Path(f'runs/{key}-acquisition.npy')
    if path.exists():
        raise FileExistsError(path)
    with opened(key) as (f,reader):
        g = f['acquisition/ElectricalSeries']
        data = g['data']
        depth = f['general/extracellular_ephys/electrodes/y'][:]
        if (g['starting_time'][()]!=0 or g['starting_time'].attrs['rate']!=30000 or 'timestamps' in g
                or data.attrs['unit']!='volts' or data.attrs['conversion']!=1. or data.attrs['offset']!=0.
                or 'channel_conversion' in g or not np.array_equal(g['electrodes'][:],np.arange(32))
                or not np.isfinite(depth).all() or np.any(np.diff(depth)<0)):
            raise ValueError('unrecognized clock, scaling or channel order')
        raw = data[:FRAMES]
        if raw.shape!=(FRAMES,32) or raw.dtype!=np.int16:
            raise ValueError('unexpected sample format')
    with path.open('xb') as f:
        np.save(f,raw,allow_pickle=False)
    return dict(asset=ASSETS[key][0],session=ASSETS[key][-1],url=transport.URL,size=transport.SIZE,
                etag=transport.ETAG,bytes=reader.fetched,depth=depth.tolist(),sha256=sha256(raw).hexdigest())


def predict(key,digest):
    raw = np.load(f'runs/{key}-acquisition.npy',mmap_mode='r',allow_pickle=False)
    if raw.shape!=(FRAMES,32) or sha256(raw).hexdigest()!=digest:
        raise ValueError('staged voltage digest mismatch')
    block = spike_band(source(raw,key,30000.,1e6,0.))
    before = sha256(block.raw).hexdigest()
    out = {}
    for arm,options in ARMS.items():
        fit = sort_ring(block,**options)
        row = cascade(block,fit)
        if row['voltage']!=before:
            raise ValueError('voltage changed between arms')
        row['extended'] = sum(u.template_version=='cross-support-1' for u in fit.units)
        row['aliases'] = [d for r in fit.discoveries for d in r.diagnostics if d.get('kind')=='shared_proposal_origin']
        row['extra_winners'] = sum(t['after']<min(a['score'] for a in t['alternatives'][:4])-1e-8
                                   for t in fit.refinement.trace if len(t.get('alternatives',()))>4)
        out[arm] = row
        del fit
    other = comparator(block)
    if before!=sha256(block.raw).hexdigest():
        raise ValueError('voltage changed between sorters')
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    return dict(source=digest,key=key,trace=out,arms=ARMS,mountainsort5=other,options=OPTIONS,
                versions={k:version(k) for k in ('numpy','torch','isosplit5','spikeinterface','mountainsort5')})


def score(key,first,second,expected):
    a,b = Path(first).read_bytes(),Path(second).read_bytes()
    if a!=b or sha256(a).hexdigest()!=expected:
        raise ValueError('prediction seal or replay mismatch')
    record = json.loads(a)
    protocol = json.loads(Path('verification/paired_range_protocol.json').read_text())
    if (record['key']!=key or record['source']!=protocol['acquisition'][key]['sha256']
            or record['arms']!=protocol['arms'] or record['options']!=protocol['ms5']):
        raise ValueError('recording or solver differs from freeze')
    trace = record['trace']['classic']
    fs = trace['rate']
    ref = {}
    with opened(key,labels=True) as (f,reader):
        units = f['units']
        cuts = np.r_[0,units['spike_times_index'][:].astype(int)]
        for i,k in enumerate(units['id'][:]):
            t = units['spike_times'][cuts[i]:cuts[i+1]]*fs
            if not np.isfinite(t).all() or np.any(np.diff(t)<0):
                raise ValueError('bad reference clock')
            ref[str(k)] = t[(t>=trace['start'])&(t<trace['stop'])].tolist()
    record.update(reference={k:len(v) for k,v in ref.items()},bytes_for_reference=reader.fetched,seal=expected)
    predictions = {}
    for arm,row in record['trace'].items():
        stages = row.pop('stages')
        predictions[arm] = stages['final']
        row['counts'] = {k:sum(map(len,v.values())) for k,v in stages.items()}
        row['coverage'] = {}
        for stage,trains in stages.items():
            any_train = sorted(x for train in trains.values() for x in train)
            row['coverage'][stage] = {k:coverage_count(t,any_train,.0002*fs) for k,t in ref.items()}
    predictions['mountainsort5'] = record.pop('mountainsort5')
    for name,pred in predictions.items():
        result = metrics(ref,pred,fs) if any(ref.values()) else None
        record[name] = dict(trains=len(pred),events=sum(map(len,pred.values())),
                            scores=None if result is None else {k:result[k] for k in ('mapping','missed','tp','fn',
                            'mapped_events','mapped_precision','recall','mapped_f1','median_us','per_unit_f1')})
    return record


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action,key,*args = sys.argv[1:]
    print(json.dumps({'stage':stage,'predict':predict,'score':score}[action](key,*args),allow_nan=False))
