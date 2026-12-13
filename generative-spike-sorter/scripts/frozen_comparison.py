"""Freeze all predictions before opening SpikeForest Units. CPU, transductive, no tuning."""
from contextlib import redirect_stdout
from hashlib import sha256,file_digest
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
import h5py
import numpy as np
import torch
from collision_audit import fixture,measured,trains
from fetch_paired import DIGEST,TARGET
from real_qualification import dandi,gin,hybrid,metrics
from gensort.inference.explicit import fit
from gensort.inference.wideband import spike_band,sort_ring


SEEDS = (316033,355193,394321,427169,466037)
OPTIONS = dict(scheme='1',filter=False,whiten=True,whitening_seed=113,progress_bar=False,n_jobs=1)


def paired_voltage():
    with TARGET.open('rb') as raw:
        if file_digest(raw,'sha256').hexdigest()!=DIGEST:
            raise ValueError('paired input digest mismatch')
    with h5py.File(TARGET) as f:
        series = f['acquisition/ElectricalSeries']
        data = series['data']
        if (series['starting_time'][()]!=0 or series['starting_time'].attrs['rate']!=30000
                or data.shape!=(3150000,4) or data.attrs['unit']!='volts' or 'channel_conversion' in series):
            raise ValueError('unexpected public acquisition metadata')
        y = (data[:].astype(np.float64)*data.attrs['conversion']+data.attrs['offset'])*1e6
    return spike_band(measured(y,30000.))


def comparator(b):
    import spikeinterface as si
    import spikeinterface.sorters as sorters
    np.random.seed(113)
    with tempfile.TemporaryDirectory() as tmp,redirect_stdout(sys.stderr):
        r = si.NumpyRecording(b.raw,b.clock.rate_hz)
        # Distinct logical node indices meet probe serialization requirements.
        # Every channel sees every other channel; not physical coordinates.
        channels = len(b.channel_ids)
        r.set_dummy_probe_from_locations(np.c_[np.arange(channels),np.zeros(channels)])
        raw = r.save(folder=Path(tmp)/'voltage',progress_bar=False)
        sorting = sorters.run_sorter('mountainsort5',raw,folder=Path(tmp)/'ms',verbose=False,**OPTIONS)
        return {str(k):(sorting.get_unit_spike_train(k)+b.start).tolist() for k in sorting.unit_ids}


def predict(b,synthetic=False):
    digest = sha256(b.raw).hexdigest()
    r = fit(b) if synthetic else sort_ring(b)
    other = comparator(b)
    if digest!=sha256(b.raw).hexdigest():
        raise ValueError('input changed between sorters')
    return dict(voltage_sha256=digest,rate=b.clock.rate_hz,start=b.start,frames=len(b.raw),
                explicit=trains(r.refinement.events),mountainsort5=other,
                truncated=sum(t.get('truncated',False) for t in r.refinement.trace),
                candidates=len(r.seeds),rejected=len(r.refinement.rejected))


def predictions():
    result = {'paired':predict(paired_voltage())}
    for key,source,seed in [('gin',list(gin())[-1],30293),('dandi',dandi(),83911)]:
        b,_,_ = hybrid(source,seed)
        result[key] = predict(b)
    for seed in SEEDS:
        for case in ('collision','burst'):
            y,_ = fixture(seed,case)
            result[f'{seed}:{case}'] = predict(measured(y),True)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    return dict(results=result,options=OPTIONS,versions={k:version(k) for k in
                ('spikeinterface','mountainsort5','isosplit5','isosplit6','scikit-learn','numpy','torch')})


def score(path):
    out = json.loads(path.read_text())
    for name,row in out['results'].items():
        fs = row['rate']
        tags = None
        if name=='paired':
            with h5py.File(TARGET) as f:
                units = f['units']
                cuts = np.r_[0,units['spike_times_index'][:].astype(int)]
                ref = {}
                for i,key in enumerate(units['id'][:]):
                    t = units['spike_times'][cuts[i]:cuts[i+1]]*fs
                    ref[str(key)] = t[(t>=row['start'])&(t<row['start']+row['frames'])].tolist()
        elif name in ('gin','dandi'):
            b,ref,tags = hybrid(list(gin())[-1],30293) if name=='gin' else hybrid(dandi(),83911)
            assert sha256(b.raw).hexdigest()==row['voltage_sha256']
        else:
            seed,case = name.split(':')
            y,ref = fixture(int(seed),case)
            assert sha256(y).hexdigest()==row['voltage_sha256']
        for method in ('explicit','mountainsort5'):
            pred = row[method]
            row[method] = dict(units=len(pred),events=sum(map(len,pred.values())),
                               trains_sha256=sha256(json.dumps(pred,sort_keys=True).encode()).hexdigest(),
                               **metrics(ref,pred,fs,tags))
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = score(Path(sys.argv[2])) if sys.argv[1:2]==['--score'] else predictions()
    print(json.dumps(report,allow_nan=False))
