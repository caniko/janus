"""DANDI 000115: real-background ring ablation and conditional P3 drift challenge."""
from dataclasses import replace
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from benchmark_cpu import comparator, lupin, scores
from collision_audit import trains
from gensort.inference.mechanics import deformation
from gensort.inference.motion import fit_relative, spline, translation
from gensort.inference.wideband import production, sort_ring, spike_band
from gensort.objective import Noise
from real_qualification import dandi


def inject(block, seed):
    """Two converging spatial footprints, each visible on both tetrodes."""
    rng = np.random.default_rng(seed)
    fs = block.clock.rate_hz
    y = block.voltage()
    truth = {'a':[], 'b':[]}
    tags = []
    for i, t in enumerate(np.arange(.1, len(y)/fs-.1, .080)):
        kind = ('isolated','burst','collision')[i%3]
        # Approach the boundary and then separate. Distinct second lobes.
        cross = .25 + .55*np.sin(np.pi*t/60)**2
        for k, shape in enumerate(([-.13,.14,-.38,-1.,-cross,-.19,.10,0.],
                                   [0.,.17,-.22,-cross,-1.,.34,-.16,-.12])):
            origin = t + k*(.00013 if kind=='collision' else .023)
            pulses = [(origin,1.)]
            if kind=='burst':
                pulses.append((origin+.003,.55))
            for center, gain in pulses:
                sample = center*fs + rng.uniform(-.45,.45)
                j = round(sample)
                x = (np.arange(j-45,j+46)-sample)*1000/fs
                wave = 1/(1+(x/(.085+.018*k))**2)-.35*np.exp(-.5*((x-.27)/.125)**2)
                y[j-45:j+46] += 240.*gain*wave[:,None]*shape
                truth['ab'[k]].append(sample/2)
                if not k:
                    tags.append(kind)
    return spike_band(replace(block,raw=y,gain_uv=(1.,)*8,offset_uv=(0.,)*8)), truth, tags


def isolated(b):
    out = {}
    for group in dict.fromkeys(b.group_ids):
        ix = np.flatnonzero(np.asarray(b.group_ids)==group)
        local = replace(b, raw=b.raw[:,ix], valid=b.valid[:,ix], group_ids=(group,)*len(ix),
                        channel_ids=tuple(b.channel_ids[i] for i in ix), gain_uv=(1.,)*len(ix), offset_uv=(0.,)*len(ix))
        pred = trains(production(local).refinement.events)
        if set(pred) & out.keys():
            raise ValueError('reused local train ID')
        out.update(pred)
    return out


def ring(seed, *, pairs_only=False):
    source = dandi()
    b, ref, tags = inject(source, seed)
    before = sha256(b.raw).hexdigest()
    previous = sort_ring(b, innovation=True, sparse=True, neighborhood='overlap', spatial_split=True)
    original = trains(previous.refinement.events)
    parent = original.copy()
    for r in previous.discoveries:
        for row in r.diagnostics:
            if row.get('kind')=='spatial_modes':
                parent[row['parent']] = sorted(t for child in row['children'] for t in parent.pop(child))
    fit = production(b)
    full = trains(fit.refinement.events)
    diagnostics = [d for r in fit.discoveries for d in r.diagnostics]
    audit = [d for d in diagnostics if d.get('kind')=='cross_support']
    modes = [d for d in diagnostics if d.get('kind')=='spatial_modes']
    trials = [a for t in fit.refinement.trace for a in t.get('alternatives',())
              if a.get('proposal')=='collision_pair']
    if previous.seeds!=fit.seeds:
        raise RuntimeError('competition must not change proposals')
    predictions = dict(overlap=parent, partitioned=original, ring=full)
    if not pairs_only:
        predictions.update(isolated=isolated(b),
                           joint_local=trains(sort_ring(b, innovation=True, sparse=True).refinement.events),
                           joint_contrast=trains(sort_ring(b, innovation=True, sparse=True,
                                                          neighborhood='contrast').refinement.events),
                           mountainsort5=comparator(b), lupin=lupin(b))
    if before!=sha256(b.raw).hexdigest() or 'gensort.evaluation' in sys.modules:
        raise RuntimeError('input mutation or evaluator import during sorting')
    results = {}
    for arm, pred in predictions.items():
        mapped = scores(ref, pred, b.clock.rate_hz, tags)
        # A second simultaneous copy on another tetrode must not count twice.
        # Report extra coincidences separately, not as labeled background errors.
        from gensort.evaluation import _match_times
        extra = {}
        for k, times in ref.items():
            extra[k] = sum(len(_match_times(np.array(times),np.array(t),.0002*b.clock.rate_hz))
                           for unit,t in pred.items() if unit!=mapped['mapping'].get(k))
        results[arm] = dict(mapped, trains=len(pred), events=sum(map(len,pred.values())),
                            other_train_coincidences=extra,
                            sha256=sha256(json.dumps(pred,sort_keys=True).encode()).hexdigest())
    return dict(seed=seed, background_sha256=sha256(source.raw).hexdigest(), voltage_sha256=before,
                seconds=len(source.raw)/source.clock.rate_hz, groups=source.group_ids,
                reference={k:len(v) for k,v in ref.items()}, cross_support=audit,
                pairs=[d for d in diagnostics if d.get('kind')=='collision_pair'],
                pair_trials=len(trials), pair_wins=sum(a['won'] for a in trials),
                spatial_modes=modes, covariance=fit.noise.covariance.tolist(), results=results)


# Known calibration, not measured anatomy. Two disjoint windows share a
# trajectory. Both groups translate; only the first has an allowed bend.
FIXED = np.array([-250.,-75.,-60.,40.,-125.,-55.,35.,12.])
DZ = np.array([0.,12.,-10.,5.,-6.,3.,5.,-2.])
DX = np.array([0.,-9.,-5.,12.,0.,0.,0.,0.])
BEND = np.array([1.,-1.,-1.,1.,0.,0.,0.,0.])


def drift_voltage(b, bend):
    fs = b.clock.rate_hz
    # Leave a gap between halves, well outside the filter edge trim.
    duration = 29.9
    count = round(duration*fs)
    windows = np.stack((b.raw[:count], b.raw[-count:]))
    t = np.arange(.05,duration,.10)
    rigid = 4*np.sin(np.pi*t/duration)
    flex = 2*np.sin(2*np.pi*t/duration) if bend else np.zeros_like(t)
    delta = rigid[:,None]*DZ + flex[:,None]*DX*BEND
    lag = np.arange(-12,13)
    wave = 1/(1+(lag/1.5)**2)
    for window in windows:
        window[np.rint(t*fs).astype(int)[:,None]+lag] += wave[None,:,None]*(FIXED+delta)[:,None,:]
    return windows


def drift_fit(windows, fs, flat):
    # Detect fiducials on the invariant primary contact. Each 100 ms bin
    # must contain one pulse above threshold; use only the strongest peak.
    rows = []
    for window in windows:
        chunks = window.reshape(-1, int(.1*fs), len(FIXED))
        j = np.argmin(chunks[:,:,0],axis=1)
        peaks = chunks[np.arange(len(j)),j]
        if (peaks[:,0] > -140).any():
            raise ValueError('missing fiducial; conditional calibration unsupported')
        rows.append(peaks)
    train,held = rows
    t = np.arange(len(train))*.1
    curve = spline(t,np.linspace(t[0],t[-1],5))
    pos = np.zeros((8,3))
    pos[:,2] = np.tile(np.arange(4)*20,2)
    pos[4:,1] = 50.
    shape = np.zeros((8,3,1))
    shape[:,0,0] = BEND
    flex,k = deformation(pos,('0',)*4+('1',)*4,[(i,i+1,1.) for i in range(3)],shape)
    rigid = translation(8,'z')
    fixed = np.tile(FIXED,(len(t),1))
    gradient = np.zeros((len(t),8,3))
    if not flat:
        gradient[:,:,0],gradient[:,:,2] = DX,DZ
    # The snapshots are 100 ms apart. Fit the full spatial covariance on
    # the first window only, excluding samples above 90 uV.
    x = windows[0]
    clean = np.max(abs(x),axis=1)<90
    cov = np.cov(x[clean].T)
    objective = Noise(np.eye(8),np.zeros((8,0)),cov).condition(np.ones_like(train,bool))
    def loss(pred):
        return float(objective.loss(torch.from_numpy(held),torch.from_numpy(pred)))
    baseline = loss(fixed)
    results = {}
    for key,modes,penalty in [('rigid_relative',rigid,None),
                              ('flexible_restricted',np.concatenate((rigid,flex),axis=2),np.diag([0.,.01*k.item()]))]:
        f = fit_relative(objective,train,fixed,curve,modes,gradient,bounds_um=[8.]*modes.shape[-1],
                         velocity=.1,stiffness=penalty,nuisance=curve.basis.T[:,:,None]*fixed)
        delta = f.pop('relative_displacement_um')
        gain = baseline-loss(fixed+np.sum(delta*gradient,axis=2))
        if f['status']!='supported_local' and (delta.any() or gain!=0):
            raise RuntimeError('failed fixed-geometry rollback')
        results[key] = dict(f, held_gain_nats=gain)
    return dict(pulses_per_window=len(t), fixed_held_nll=baseline,models=results)


def motion():
    b = spike_band(dandi())
    rows = {}
    for name in ('rigid','bend','unsupported_gradient'):
        windows = drift_voltage(b,name=='bend')
        rows[name] = dict(drift_fit(windows,b.clock.rate_hz,name=='unsupported_gradient'),
                          voltage_sha256=sha256(windows).hexdigest())
    return rows


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action,*args = sys.argv[1:]
    if action=='pairs':
        result = ring(int(args[0]),pairs_only=True)
    else:
        result = {'ring':ring,'motion':motion}[action](*map(int,args))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
