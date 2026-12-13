"""Independent analytic pulse injection. Only seeds, fixed operator bank and voltage enter refinement."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from gensort.contracts import Block, Clock, Unit, Event
from gensort.inference.refine import refine
from gensort.model import fit_coefficients
from gensort.objective import Noise, fit_noise
from gensort.readers import NCS
from scipy.ndimage import maximum_filter1d


def challenge(train, background, scale, *, order=4, width=4, diagnostics=False, spike_band=False):
    fir = np.array([1.])
    if spike_band:
        fir = -np.hanning(49)/24
        fir[24] += 1
    halo = len(fir)//2

    def transform(y):
        if not halo:
            return y
        return np.column_stack([np.convolve(column,fir,'same') for column in y.T])

    center = np.median(train,axis=0)
    x = train-center
    delta = np.diff(x,axis=0,prepend=x[:1])
    flagged = np.zeros(len(x),bool)
    for signal in (x,delta):
        flagged |= (abs(signal)>5*np.median(abs(signal),axis=0)/.67448975).any(axis=1)
    clean = ~maximum_filter1d(flagged,81+2*halo)
    if halo:
        clean[:halo] = clean[-halo:] = False
    noise, _ = fit_noise(transform(x),np.ones_like(x,bool),clean,order=order)
    group = np.arange(x.shape[1])//width
    noise = Noise(noise.coordinates,noise.phi,noise.covariance*(group[:,None]==group))
    raw = background-center
    clock = Clock('0','development',len(raw),0.,32000.)
    valid = np.ones_like(raw,bool)
    if halo:
        valid[:halo] = valid[-halo:] = False
    block = Block(clock,0,tuple('abcd'),('g',)*4,raw,valid,(1.,)*4,(0.,)*4)
    bank, coeff, seeds, positions = [], [], [], {}
    def pulse(t):
        return np.exp(-.5*(t/2.)**2)-.35*np.exp(-.5*((t-5)/2.)**2)
    for k, footprint in enumerate((np.array([-1.,-.3,.2,0.]),np.array([.3,-1.,-.2,.1]))):
        nodes = np.convolve(pulse(np.arange(-14,15)),fir)[:,None]*footprint
        norm = np.linalg.norm(nodes)
        coeff.append(fit_coefficients(nodes/norm))
        bank.append(Unit(unit_id=str(k),template_version='v',baseline_amplitude_uv=scale*norm,
                         reference_grid_id='injection',baseline_status='declared_reference',calibration_record_id='known-bank',
                         support_channel_ids=block.channel_ids,group_ids=('g',)))
        for j, lag in enumerate((0,.3,1.,2.,8.,12.)):
            t = 100+j*200+k*lag
            initial = round(t)+(-1 if k==0 else 0)
            ident = f'{j}:{k}'
            positions[ident] = t
            raw += scale*pulse(np.arange(len(raw))-t)[:,None]*footprint
            seeds.append(Event(unit_id=str(k),template_version='v',event_id=ident,segment_id='0',clock_id=clock.clock_id,
                                sample_index=initial,fractional_offset=0.,amplitude_rel=.85,
                                time_seconds=clock.seconds(initial),status='provisional'))
    if halo:
        raw[:] = transform(raw)
    result = refine(block,noise,bank,coeff,seeds)
    errors = [abs(e.sample_index+e.fractional_offset-positions[e.event_id]) for e in result.events]
    summary = dict(retained=len(errors),injected=len(positions),median_error_samples=float(np.median(errors)) if errors else None,
                   within_point_two_ms=sum(err<=6.4 for err in errors))
    if diagnostics:
        # Noise is trained once, before injection. Score independent unaltered
        # held voltage and check the same candidate set on the no-injection arm.
        original = transform(background-center)
        control = Block(clock,0,block.channel_ids,block.group_ids,original,block.valid,block.gain_uv,block.offset_uv)
        null_fit = refine(control,noise,bank,coeff,seeds)
        y = torch.from_numpy(original)
        objective = noise.condition(block.valid)
        return summary | dict(no_injection_retained=len(null_fit.events),screen=objective.diagnostics(y),
                              nll_per_scalar=float(objective.loss(y,torch.zeros_like(y)))/objective.scored,
                              minimum_eigenvalue=float(np.linalg.eigvalsh(noise.covariance).min()),
                              monotone=all(t['after']<=t['before'] for t in result.trace+null_fit.trace))
    return summary | dict(events=[asdict(e) for e in result.events],trace=result.trace)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(69241)
    stationary = challenge(rng.normal(size=(8192,4)),rng.normal(size=(1280,4)),25.)
    with NCS(sorted(Path('data/gate_a/ncs').glob('CSC*.ncs')),clock_id='gin-574',group_id='CSC') as r:
        real = challenge(r.read('0',0,160000,r.channel_ids).voltage(),r.read('0',160000,161280,r.channel_ids).voltage(),200.)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    passed = (stationary['within_point_two_ms']==12 and stationary['median_error_samples']<=.2
              and all(t['after']<=t['before'] for case in (stationary,real) for t in case['trace']))
    print(json.dumps(dict(passed=passed,stationary=stationary,gin=real,scope='Known bank, jittered seeds; not blind recovery. GIN AR inadequate, scores uncalibrated.'),allow_nan=False))
