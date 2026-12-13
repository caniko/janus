"""Isolate the preserved collision failure or run the frozen synthetic matrix."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from independent_eval import simulate,hard
from gensort.contracts import Block,Clock
from gensort.inference.explicit import fit
from gensort.inference.transfer import integer_kernel


SEEDS = (115283,128873,174137,205019,236677)
CONFIG = json.loads(Path('configs/independent_eval.json').read_text())


def fixture(seed,case):
    if case not in ('identical','burst'):
        return simulate(CONFIG,seed,case)
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(CONFIG['frames'],4))
    ref = {'0':[],'1':[]}
    for i,t in enumerate(range(200,len(y)-500,360)):
        for k in range(2):
            at = t+150*k+rng.uniform(-.45,.45)
            pulses = [(at,29.)]
            if case=='burst':
                pulses.append((at+50,16.))
            for center,amp in pulses:
                j = round(center)
                x = np.arange(j-15,j+16)-center
                y[j-15:j+16,0 if case=='identical' else k] -= amp/(1+(x/1.6)**2)
                ref[str(k)].append(center)
    return y,ref


def measured(y,rate=20000.):
    return Block(Clock('clip','adc',len(y),0.,rate),0,tuple('abcd'),('g',)*4,y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)


def trains(events):
    out = {}
    for e in events:
        out.setdefault(e.unit_id,[]).append(e.sample_index+e.fractional_offset)
    return out


def observed(y,align):
    result = fit(measured(y),align=align)
    r = result.discovery
    a = result.refinement
    t0 = {e.event_id:e.sample_index for e in result.seeds}
    peaks = {}
    for u,c in zip(r.units,r.coefficients):
        wave = integer_kernel(u,c)
        peaks[u.unit_id] = int(abs(wave).max(axis=1).argmax())-len(wave)//2
    return dict(status=r.status,peak_offsets=peaks,proposals=dict(Counter(e.unit_id for e in result.seeds)),
                rejected=len(a.rejected),accepted=dict(Counter(e.unit_id for e in a.events)),
                max_move=max((abs(e.sample_index-t0[e.event_id]+e.fractional_offset) for e in a.events),default=None),
                amplitude_range=[min(e.amplitude_rel for e in a.events),max(e.amplitude_rel for e in a.events)] if a.events else None,
                truncated=sum(t.get('truncated',False) for t in a.trace),
                gain=sum(t['before']-t['after'] for t in a.trace if 'before' in t),
                event_sha256=hashlib.sha256(json.dumps([asdict(e) for e in a.events],sort_keys=True).encode()).hexdigest(),
                predictions={'P1':trains(r.events),'proposals':trains(result.seeds),'refined':trains(a.events)})


def evaluate(repro=False):
    jobs = [(79631,'collision')]+([] if repro else [(s,k) for s in SEEDS for k in ('collision','burst','attenuated','noise','identical')])
    rows = {}
    for seed,case in jobs:
        y,_ = fixture(seed,case)
        row = dict(voltage_sha256=hashlib.sha256(y).hexdigest())
        if seed==79631:
            row['original'] = observed(y,False)
        row['aligned'] = observed(y,True)
        rows[f'{seed}:{case}'] = row
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    for seed,case in jobs:
        _,ref = fixture(seed,case)
        row = rows[f'{seed}:{case}']
        for key in ('original','aligned'):
            if key not in row:
                continue
            item = row[key]
            item['scores'] = {name:hard(ref,pred,4.) for name,pred in item.pop('predictions').items()}
    return rows


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(evaluate('--repro' in sys.argv),allow_nan=False))
