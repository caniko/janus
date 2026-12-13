"""Voltage-only adaptation, conditional prediction of a withheld electrode.

Training and prediction windows have independent noise, same simulated cells.
No injected labels, witnesses or coordinates enter discovery or refinement.
"""
from dataclasses import replace
from hashlib import sha256
import json
import sys

import numpy as np
import torch
from scipy.signal import lfilter

from gensort.contracts import Clock,Block
from gensort.inference import discover
from gensort.inference.refine import refine
from gensort.inference.transfer import matched_seeds
from gensort.model import render
from gensort.objective import fit_noise,Noise


def simulate(rng,n):
    z = rng.normal(size=(n,4))+.35*rng.normal(size=(n,1))
    y = lfilter([1.],[1.,-.35],z,axis=0)
    positions = []
    for i,t in enumerate(range(200,n-500,360)):
        for k,pos in enumerate((t,t+(rng.integers(1,12) if i%5==0 else 146))):
            at = pos+rng.uniform(-.45,.45)
            x = np.arange(pos-20,pos+21)-at
            wave = (1/(1+(x/1.35)**2)-.35/(1+((x-4)/2.)**2))
            footprint = np.array([-29.,-2.,1.,-9.] if k==0 else [1.,-27.,-3.,8.])
            y[pos-20:pos+21] += wave[:,None]*footprint*rng.uniform(.65,1.35)
            positions.append(float(at))
    return y,np.array(positions)


def measured(x,sid):
    n,d = x.shape
    return Block(Clock(sid,'adc',n,0.,20000.),0,tuple('abcd'[:d]),('g',)*d,x,np.ones_like(x,bool),(1.,)*d,(0.,)*d)


def adapt(training,visible):
    # Fit on all four training channels, then receive ONLY three prediction channels.
    first = discover(measured(training,'training'),shared_windows=True)
    if not first.units:
        return dict(status=first.status),None,None
    clean = np.ones(len(training),bool)
    for candidate in first.candidates:
        t = candidate['sample_index']
        clean[max(0,t-32):t+33] = False
    noise, count = fit_noise(training,np.ones_like(training,bool),clean)
    b = measured(visible,'prediction')
    bank = {u.key:(u,c) for u,c in zip(first.units,first.coefficients)}
    # Hold the dictionary fixed. Relearning PCA on a shorter, lower-dimensional
    # target does not produce a transferable set of unit identifiers.
    subset = [replace(u,support_channel_ids=b.channel_ids) for u in first.units]
    events = matched_seeds(b,subset,[c[:,:3] for c in first.coefficients])
    if not events:
        return dict(status='no_transfer',train=len(bank)),None,None
    marginal = Noise(np.eye(3),noise.phi[:3],noise.covariance[:3,:3])
    result = refine(b,marginal,subset,[c[:,:3] for c in first.coefficients],events,hypotheses=4,iterations=16)
    def prediction(rows):
        if not rows:
            return np.zeros(len(visible))
        def values(data):
            return torch.tensor(data,dtype=torch.float64)
        return render(b.clock,torch.tensor([e.sample_index for e in rows]),values([e.fractional_offset for e in rows]),
                      values([e.amplitude_rel for e in rows]),values([bank[e.key][0].baseline_amplitude_uv for e in rows]),
                      torch.from_numpy(np.stack([bank[e.key][1][:,3:] for e in rows]))).numpy().ravel()
    return dict(status='compared',training_rows=count,units=len(bank),seed_units=len({e.key for e in events}),
                before=len(events),after=len(result.events),scores=result.score_type,
                monotone=all(t['after']<=t['before'] for t in result.trace if 'after' in t)),prediction(events),prediction(result.events)


def measure(seed):
    rng = np.random.default_rng(seed)
    train,_ = simulate(rng,46000)
    evaluation,positions = simulate(rng,15200)
    report,before,after = adapt(train,evaluation[:,:3].copy())
    if before is None:
        return report|dict(passed=False)
    held = evaluation[:,3]
    mask = np.zeros(len(held),bool)
    for t in positions[np.flatnonzero(np.diff(positions)<20)]:
        mask[int(t)-20:int(t)+33] = True
    def rss(x,ix):
        return float(np.sum((held[ix]-x[ix])**2))
    r = {name:[rss(x,slice(None)),rss(x,mask)] for name,x in [('null',np.zeros_like(held)),('P1',before),('P2',after)]}
    return report|dict(seed=seed,held_rss_total_overlap=r,prediction_sha256=sha256(after.tobytes()).hexdigest(),
                       passed=report['monotone'] and all(a<b<c for a,b,c in zip(r['P2'],r['P1'],r['null'])))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = [measure(s) for s in (3571,9857,13933,66029,87179,31907)]
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(dict(cases=results,passed=all(r['passed'] for r in results)),allow_nan=False))
