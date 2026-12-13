"""P2-03 within-recording conditional prediction, not new-animal generalization."""
import json
import sys
import numpy as np
import torch
from scipy.signal import find_peaks,lfilter

from gensort.contracts import Block,Clock
from gensort.inference import discover
from gensort.inference.topology import joint_fit,schedules
from gensort.objective import fit_noise


def segment(rng, mode, sid, n=22000):
    z = rng.normal(size=(n,4))+.25*rng.normal(size=(n,1))
    y = lfilter([1.],[1.,-.24],z,axis=0)
    witness = rng.normal(size=(n,3))
    x = np.arange(-12,13)
    pulse = (1/(1+(x/1.6)**2)-.32/(1+((x-5)/2.)**2))[:,None]
    foot = np.array([-24.,8.,3.,1.])
    other = np.array([3.,-4.,-16.,7.])
    prev = None
    for j,t in enumerate(range(200,n-500,510)):
        lag = int(rng.integers(43,179)) if mode=='burst' else 80
        if mode=='burst' and j%2==0:
            lag = 80
        for k,pos in enumerate((t,t+lag,t+(lag+3 if j%3==0 else 300))):
            witness[pos,k] += 18.
            if k==2:
                wave = other
            elif mode=='burst':
                gain = 1. if prev is None else 1.-.65*np.exp(-(pos-prev)/160.)
                wave = gain*foot
                prev = pos
            else:
                wave = foot if k==0 else foot*.65+np.array([0.,0.,5.,-2.])
            y[pos-12:pos+13] += pulse*wave
    trains = {name:find_peaks(witness[:,k],height=8,distance=30)[0] for k,name in enumerate('abc')}
    block = Block(Clock(sid,'adc',n,0.,20000.),0,tuple('1234'),('local',)*4,y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)
    return block,trains


def evaluate(mode,seed):
    rng = np.random.default_rng(seed)
    train,train_times = segment(rng,mode,'train')
    val,dev_times = segment(rng,mode,'selection')
    clean = np.ones(len(train.raw),bool)
    for t in train_times.values():
        clean[t[:,None]+np.arange(-32,33)] = False
    noise,count = fit_noise(train.voltage(),train.valid,clean)
    first = discover(train,shared_windows=True)
    groups = dict.fromkeys(train_times,'local')
    fitted, audit = joint_fit(train,val,noise,train_times,dev_times,groups,clean,half=12)
    # P1 comparator with one observation per multichannel window, not per trigger.
    # Map each trigger class using training voltage alone, never held-out voltage.
    fixed = []
    for t in train_times.values():
        mean = train.raw[t[:,None]+np.arange(-12,13)].mean(axis=0)
        candidates = [np.zeros_like(mean)]
        for u,c in zip(first.units,first.coefficients):
            nodes = np.pad(c,((1,1),(0,0)))
            w = (nodes[:-2]+4*c+nodes[2:])/6*u.baseline_amplitude_uv
            mid = len(w)//2
            candidates.extend(w[mid+i-12:mid+i+13] for i in range(-3,4))
        fixed.append(min(candidates,key=lambda v:np.sum((mean-v)**2)))
    test,test_times = segment(rng,mode,'evaluation')
    obj = noise.condition(test.valid)
    target = torch.from_numpy(test.voltage())
    p1 = np.zeros_like(test.raw)
    for t,w in zip(test_times.values(),fixed):
        for i in t:
            p1[i-12:i+13] += w
    p2 = fitted.dictionary.predict(test.clock,schedules(test,test_times,fitted.partition))[0]
    nll = {k:float(obj.loss(target,pred)) for k,pred in [('P1',torch.from_numpy(p1)),('P2',p2),('null',torch.zeros_like(target))]}
    return dict(training_rows=count,p1_status=first.status,p1_units=len(first.units),partition=fitted.partition,
                p1_flags=first.flags,coincident=sum(c['status']=='coincident_trigger' for c in first.candidates),
                nll=nll,selection=audit,seed=seed)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases = {f'{mode}_{seed+i}': evaluate(mode,seed+i) for seed in (72133,83261)
             for i,mode in enumerate(('burst','coupled'))}
    passed = all(r['partition']==((('a','b'),('c',)) if k.startswith('burst') else (('a',),('b',),('c',)))
                 and r['nll']['P2']<r['nll']['P1']<r['nll']['null'] for k,r in cases.items())
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(dict(cases=cases,passed=passed,
                     scope='Disjoint adaptation/selection/evaluation blocks; same synthetic cells. Lorentzian pulses, independent witness triggers. Not a blind detection score.'),allow_nan=False))
