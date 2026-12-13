"""Synthetic fixed-bank dense profile. Measure actual chunk reads and event writes."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter
import numpy as np
import torch
from gensort.contracts import Clock,Block,Unit
from gensort.inference.dense import Atom,dense_core,neighbors,local_candidates
from gensort.model import fit_coefficients
from gensort.objective import Noise


def fixture(path,n,d,shank_count,seed,*,staggered=False,stress=False):
    rng = np.random.default_rng(seed)
    ids = tuple(f'c{i}' for i in range(d))
    shanks = {k:str(i%shank_count) for i,k in enumerate(ids)}
    pos = {k:[(i%shank_count)*250.,16.*((i//shank_count)%2) if staggered else 0.,
              (i//shank_count)*(15. if staggered else 20.)] for i,k in enumerate(ids)}
    atoms,truth = [],[]
    for i in range(0,d,8):
        anchor = ids[i+(i//8)%shank_count]
        keys = neighbors(pos,shanks,anchor,radius_um=41.,max_contacts=4)
        unit = Unit(unit_id=str(i),template_version='v',baseline_amplitude_uv=45.,reference_grid_id='physical',
                    baseline_status='declared_reference',calibration_record_id='fixed-bank',support_channel_ids=keys,
                    group_ids=(shanks[anchor],))
        pulse = np.exp(-.5*(np.arange(-10,11)/1.5)**2)[:,None]
        spatial = np.array([[-1.,-.35,.15,-.1]])[:,:len(keys)]
        atoms.append(Atom(unit,fit_coefficients(pulse/np.linalg.norm(pulse)),spatial/np.linalg.norm(spatial)))
    with path.open('xb') as f:
        for start in range(0,n,2048):
            y = rng.normal(size=(min(2048,n-start),d))+.25*rng.normal(size=(min(2048,n-start),1))
            for i,a in enumerate(atoms):
                t = 150+(i//2)*326+(i%2)*2 if stress else 150+i*163
                if t+16>=len(y):
                    continue
                at = t+rng.uniform(-.45,.45)
                ix = [ids.index(k) for k in a.unit.support_channel_ids]
                x = np.arange(t-10,t+11)-at
                if stress:
                    # Heavy tails, rebound and weak followers, not the bank's Gaussian.
                    pulse = (6. if i%2 else 24.)*(1/(1+(x/1.6)**2)-.3*np.exp(-.5*((x-4)/2)**2))
                else:
                    pulse = 27.*np.exp(-.5*(x/1.5)**2)
                y[t-10:t+11,ix] += pulse[:,None]*a.spatial
                truth.append((a.unit.unit_id,start+at))
            y.tofile(f)
    return ids,shanks,atoms,truth


def scan(path,ids,shanks,atoms,permutation,propose=local_candidates):
    d = len(ids)
    n = path.stat().st_size//(8*d)
    clock = Clock('0','adc',n,0.,20000.)
    peak = total = 0
    start_time = perf_counter()
    cov = np.eye(d)+.0625
    noise = Noise(np.eye(d),np.zeros((d,0)),cov)
    h = hashlib.sha256()
    with path.open('rb') as f,tempfile.TemporaryFile() as output:
        for left in range(0,n,2048):
            right = min(left+2048,n)
            a,b = max(0,left-192),min(n,right+192)
            f.seek(a*d*8)
            data = np.fromfile(f,dtype=np.float64,count=(b-a)*d).reshape(-1,d)[:,permutation]
            channels = tuple(ids[i] for i in permutation)
            block = Block(clock,a,channels,tuple(shanks[k] for k in channels),data,np.ones_like(data,bool),(1.,)*d,(0.,)*d)
            rows,trace = dense_core(block,noise,atoms,left,right,propose=propose)
            assert all(x['after']<=x['before'] for x in trace)
            encoded = json.dumps([asdict(e) for e in rows],sort_keys=True,allow_nan=False).encode()+b'\n'
            output.write(encoded)
            h.update(encoded)
            peak = max(peak,b-a)
            total += len(rows)
        output.flush()
        elapsed = perf_counter()-start_time
        perf = dict(elapsed_s=elapsed,recording_s_per_wall_s=n/20000/elapsed,output_bytes=output.tell(),
                    max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        output.seek(0)
        # Evaluation only; no full-duration event accumulation by the worker.
        observed = [e for line in output for e in json.loads(line)]
    return observed,dict(frames=n,channels=d,units=len(atoms),peak_frames=peak,events=total,sha256=h.hexdigest()),perf


def measure(n,d,shanks,seed,*,permuted=False,propose=local_candidates,full=False):
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/'voltage.dat'
        ids,groups,atoms,truth = fixture(path,n,d,shanks,seed)
        order = np.random.default_rng(seed).permutation(d) if permuted else np.arange(d)
        events,row,perf = scan(path,ids,groups,atoms,order,propose)
        pred = [(e['unit_id'],e['sample_index']+e['fractional_offset']) for e in events]
        row.update(shanks=shanks,seed=seed,oracle='known bank',permuted=permuted,
                   correct_ids=[k for k,_ in pred]==[k for k,_ in truth],reference_count=len(truth),
                   max_timing_error=max((abs(t-u) for (_,t),(_,u) in zip(pred,truth)),default=None))
        return row,perf,events if full else pred


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = [measure(n,32,1,11833) for n in (4096,16384)]
    print(json.dumps(dict(runs=[r[0] for r in results]),allow_nan=False))
    print(json.dumps([r[1] for r in results]),file=sys.stderr)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
