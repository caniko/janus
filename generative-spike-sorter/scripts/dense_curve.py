"""Frozen dense proposals: original stress cases plus shared-contact SNR x timing matrix."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import torch
from dense_profile import fixture,scan
from gensort.contracts import Block,Clock
from gensort.inference.dense import dense_core,local_candidates
from gensort.objective import Noise


def recovery(reference,predicted):
    # Within-unit intervals are hundreds of frames. No match can span two references.
    unmatched = list(reference)
    deviations = []
    for key,t in predicted:
        for k,r in unmatched:
            if k==key and abs(r-t)<=1:
                unmatched.remove((k,r))
                deviations.append(abs(t-r))
                break
    n = len(deviations)
    total = len(reference)+len(predicted)
    return dict(events=len(predicted),expected=len(reference),matched=n,
                precision=n/len(predicted) if predicted else None,recall=n/len(reference) if reference else None,
                f1=2*n/total if total else None,unmatched_reference=len(unmatched),
                median_samples=float(np.median(deviations)) if n else None)


def original(path,d,shanks,seed):
    ids,groups,atoms,reference = fixture(path,4096,d,shanks,seed,staggered=shanks!=1,stress=True)
    out = {}
    for name,method in [('empirical',local_candidates),('marginal',None)]:
        events,row,_ = scan(path,ids,groups,atoms,np.arange(d),method)
        estimates = [(e['unit_id'],e['sample_index']+e['fractional_offset']) for e in events]
        out[name] = dict(**recovery(reference,estimates),sha256=row['sha256'],
                         lower_bound=sum(e['amplitude_rel']==.25 for e in events))
    return out


def setup(path):
    ids,groups,atoms,_ = fixture(path,2048,32,1,62783)
    a,b = atoms[:2]
    # Both footprints see contact 1. The peaks are on different contacts.
    ids_a = a.unit.support_channel_ids
    ids_b = (ids[4],ids_a[1],ids[5],ids[6])
    b = replace(b,unit=replace(b.unit,support_channel_ids=ids_b))
    return ids,groups,(a,b)


def trial(bank,seed,snr,separation,*,control=None,n=4096):
    ids,groups,atoms = bank
    rng = np.random.default_rng(seed)
    d = len(ids)
    y = rng.normal(size=(n,d))+.25*rng.normal(size=(n,1))
    targets = []
    for t in range(160,n-140,320):
        if control=='noise':
            break
        delta = rng.uniform(-.45,.45)
        for i,a in enumerate(atoms):
            if i and control=='stationary':
                continue
            at = t+delta+i*separation
            j = round(at)
            x = np.arange(j-10,j+11)-at
            pulse = 1/(1+(x/1.6)**2)-.3*np.exp(-.5*((x-4)/2)**2)
            ix = [ids.index(k) for k in a.unit.support_channel_ids]
            amp = (snr if i else 18.)*np.sqrt(1.0625)/abs(a.spatial).max()
            y[j-10:j+11,ix] += amp*pulse[:,None]*a.spatial
            targets.append((a.unit.unit_id,at))
    block = Block(Clock('s','adc',n,0.,20000.),0,ids,tuple(groups.values()),y,np.ones_like(y,bool),(1.,)*d,(0.,)*d)
    noise = Noise(np.eye(d),np.zeros((d,0)),np.eye(d)+.0625)
    report = {}
    for name,method in [('empirical',local_candidates),('marginal',None)]:
        rows,trace = dense_core(block,noise,atoms,0,n,propose=method)
        pred = [(e.unit_id,e.sample_index+e.fractional_offset) for e in rows]
        weak = atoms[1].unit.unit_id
        report[name] = dict(all=recovery(targets,pred),weak=recovery([p for p in targets if p[0]==weak],
                                                                  [p for p in pred if p[0]==weak]),
                            proposed=sum(len(t['ids']) for t in trace),
                            null_wins=sum(not t['selected'] for t in trace),
                            amplitude_floor=sum(e.amplitude_rel==.25 for e in rows))
    return report


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        before = {str(seed):original(path/str(seed),d,s,seed) for d,s,seed in [(64,1,18378),(64,2,27144),(32,4,83402)]}
        bank = setup(path/'setup')
        curves = [dict(snr=snr,separation_ms=dt/20,seed=82321+10*snr+j,
                       **trial(bank,82321+10*snr+j,snr,dt)) for snr in (4,6,8,12) for j,dt in enumerate((1,3,7,15))]
        controls = {k:trial(bank,90173,0,0,control=k,n=16384) for k in ('noise','stationary')}
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(dict(original=before,curve=curves,controls=controls),allow_nan=False))
