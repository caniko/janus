"""Development audit on voltage only. No imports from the paired scoring scripts."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.signal import find_peaks

from gensort.contracts import Block,Clock
from gensort.inference.explicit import background
from gensort.inference.mixing import screen
from gensort.inference.refine import refine
from gensort.inference.transfer import integer_kernel,matched_seeds
from gensort.inference.wideband import sort_ring,spike_band
from gensort.objective import fit_noise,HISTORY


def bands(key):
    info = json.loads(Path('verification/paired_range_protocol.json').read_text())['acquisition'][key]
    raw = np.load(f'runs/{key}-acquisition.npy',mmap_mode='r',allow_pickle=False)
    if raw.shape!=(900000,32) or raw.dtype!=np.int16 or sha256(raw).hexdigest()!=info['sha256']:
        raise ValueError('voltage does not match protocol')
    for i,part in enumerate(np.split(raw,3)):
        clock = Clock(f'{key}-{i}','adc',len(part),10.*i,30000.)
        block = Block(clock,0,tuple(map(str,range(32))),tuple(str(j//4) for j in range(32)),
                      part,np.ones_like(part,bool),(1e6,)*32,(0.,)*32)
        yield spike_band(block)


def witness(b,g):
    sl = slice(4*g,4*g+4)
    return replace(b,raw=b.raw[:,sl],valid=b.valid[:,sl],group_ids=b.group_ids[sl],
                   channel_ids=b.channel_ids[sl],gain_uv=(1.,)*4,offset_uv=(0.,)*4)


def transfer(train,b,fit):
    seeds = matched_seeds(b,fit.units,fit.coefficients,noise=fit.noise,calibration=train)
    return refine(b,fit.noise,fit.units,fit.coefficients,seeds,hypotheses=4,iterations=16,
                  backend='quadratic',sparse=True).events


def rows(t,amp,voltage,response,pulse):
    # The anchor, clock phase and gain are estimated on the witness alone.
    centers = np.floor(t+.5).astype(int)
    indices = centers[:,None]+np.arange(-7,8)
    if len(t) and (indices.min()<HISTORY or indices.max()>=len(voltage)):
        raise ValueError('incomplete innovation support')
    features = np.einsum('t,ntc->nc',pulse,voltage[indices])
    target = response[indices-HISTORY].reshape(len(t),15*response.shape[1])
    return t,amp,features,target


def audit(blocks,g):
    core = [witness(b,g) for b in blocks]
    train = core[0]
    fit = sort_ring(train,innovation=True,sparse=True)
    r = fit.discoveries[0]
    result = dict(status=r.status,observer=g^1,units={},flags=r.flags)
    if not fit.units:
        return result
    events = [fit.refinement.events]+[transfer(train,b,fit) for b in core[1:]]
    # Cholesky order matters: the last four innovations condition on the
    # witness quartet. Never feed their samples to detection or assignment.
    signals = [np.column_stack((x.raw,witness(b,g^1).raw)) for b,x in zip(blocks,core)]
    valid = np.ones(signals[0].shape,bool)
    noise,n = fit_noise(signals[0],valid,background(train,r.candidates))
    result['background_rows'] = n
    op = noise.condition(valid)
    responses = [next(op.whiten(torch.from_numpy(y))).numpy()[:,4:] for y in signals]
    result['train_hashes'] = [sha256(json.dumps([(e.key,e.sample_index,e.fractional_offset,e.amplitude_rel)
                             for e in part]).encode()).hexdigest() for part in events]
    # Sensitivity analysis: remove all events within 2 ms of another
    # refined witness event, including those assigned to other templates.
    isolated = []
    for part in events:
        t = np.array([e.sample_index+e.fractional_offset for e in part])
        gaps = np.diff(np.r_[-np.inf,t,np.inf])
        isolated.append(np.minimum(gaps[:-1],gaps[1:])>=.002*train.clock.rate_hz)
    for u,c in zip(fit.units,fit.coefficients,strict=True):
        wave = integer_kernel(u,c)
        h = len(wave)//2
        pulse = wave[h-7:h+8,np.argmax(np.sum(wave[h-7:h+8]**2,axis=0))]
        windows,alone,positions = [],[],[]
        for b,y,part,mask in zip(core,responses,events,isolated):
            ids = [i for i,e in enumerate(part) if e.key==u.key]
            selected = [part[i] for i in ids]
            times = np.array([e.sample_index-b.start+e.fractional_offset for e in selected])
            amp = np.array([e.amplitude_rel for e in selected])
            windows.append(rows(times,amp,b.raw,y,pulse))
            alone.append(tuple(v[mask[ids]] for v in windows[-1]))
            positions.append((times+b.start).tolist())
        result['units'][u.unit_id] = screen(windows,train.clock.rate_hz)
        result['units'][u.unit_id]['isolated'] = screen(alone,train.clock.rate_hz)
        result['units'][u.unit_id]['positions'] = positions
    return result


def controls(seed,kind):
    # A deliberately pooled threshold witness. The screen never sees pulse
    # times, source identifiers or the expected number of components.
    rng = np.random.default_rng(seed)
    pulse = np.exp(-.5*(np.arange(-7,8)/1.4)**2)
    windows = []
    for i in range(3):
        y = rng.normal(size=(60000,8))
        if kind!='noise':
            for t in range(80,len(y)-160,300):
                direction = rng.choice([-1.,1.])
                strength = rng.uniform(.7,1.3)
                side = direction if kind not in ('gain','burst') else 1.
                target = (-side if i==2 and kind=='reversal' else side)
                if kind=='uncoupled':
                    target = rng.choice([-1.,1.])
                footprint = np.array([-28.,12.*side,2.,-3.,6.,10.*target,-2.,3.])
                if kind=='common':
                    footprint[:] = -28.
                y[t-7:t+8] += strength*pulse[:,None]*footprint
                if kind=='burst':
                    y[t+53:t+68] += .6*strength*pulse[:,None]*footprint
        peaks,_ = find_peaks(-y[:,0],height=9.,distance=20)
        windows.append(rows(peaks.astype(float),-y[peaks,0]/28,y[:,:4],y[HISTORY:,4:],pulse))
    return screen(windows,15000.)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    key, = sys.argv[1:]
    if key=='controls':
        out = {kind:[controls(seed,kind) for seed in (710113,734177,760301,788389,811411)]
               for kind in ('mixed','gain','burst','noise','common','uncoupled','reversal')}
    else:
        blocks = tuple(bands(key))
        groups = [audit(blocks,g) for g in range(8)]
        out = dict(groups=groups,decisions=Counter(u['decision'] for g in groups for u in g['units'].values()),
                   windows=[dict(start=b.clock.seconds(b.start),frames=len(b.raw),sha256=sha256(b.raw).hexdigest())
                            for b in blocks])
    assert not {'gensort.synthetic','gensort.evaluation','gensort.reference_scores','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(out,allow_nan=False))
