"""DANDI 000115: real-background ring ablation and conditional P3 drift challenge."""
from bisect import bisect_left
from collections import Counter, defaultdict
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
from gensort.inference.transfer import _score_proposals, _select_seeds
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


def _cascade(fit, peaks, ref, tags, mapping, rate):
    """Partition misses on the two injected trains, after fixing the output mapping."""
    roots = {child:d['parent'] for r in fit.discoveries for d in r.diagnostics
             if d.get('kind')=='spatial_modes' for child in d['children']}
    parents = {k:roots.get(u,u) for k,u in mapping.items()}
    if set(parents)!=set(ref) or len(set(parents.values()))!=2:
        raise ValueError('loss attribution needs two mapped, distinct template origins')
    times = defaultdict(list)
    centers = {}
    trace = {i:row for row in fit.refinement.trace for i in row['ids']}
    for u,t in peaks:
        times['peak',u].append((t,''))
    for e in fit.seeds:
        times['seed',e.unit_id].append((e.sample_index,e.event_id))
        centers[e.event_id] = e.sample_index
    for e in fit.refinement.events:
        t = e.sample_index+e.fractional_offset
        times['event',e.unit_id].append((t,e.event_id))
        times['parent',roots.get(e.unit_id,e.unit_id)].append((t,e.event_id))
    for x in times.values():
        x.sort()

    def near(stage,unit,t,radius):
        x = times[stage,unit]
        i = bisect_left(x,(t-radius,))
        j = i
        while j<len(x) and x[j][0]<=t+radius:
            j += 1
        return {key for _,key in x[i:j]}

    tol = .0002*rate
    reach = tol+1  # one sample of refinement travel
    counts = {k:Counter() for k in ref}
    for n,tag in enumerate(tags):
        if tag!='collision':
            continue
        targets = {k:x[n] for k,x in ref.items()}
        available = {k:near('seed',u,targets[k],reach) for k,u in parents.items()}
        lo,hi = min(targets.values())-reach,max(targets.values())+reach
        # A joint trial with extra coincident atoms isn't a clean pair.
        # Keep neighbors outside this window, just as refinement does.
        def clean(trial):
            ids = trial['ids']
            return (sum(lo<=centers[i]<=hi for i in ids)==2
                    and all(not keys.isdisjoint(ids) for keys in available.values()))
        for k,t in targets.items():
            keys = available[k]
            if near('event',mapping[k],t,tol):
                reason = 'hit'
            elif near('parent',parents[k],t,tol):
                reason = 'other_spatial_child'
            elif not keys:
                reason = 'suppressed' if near('peak',parents[k],t,reach) else 'no_peak'
            else:
                row = trace[next(iter(keys))]
                if not keys.isdisjoint(row.get('selected',())):
                    reason = 'outside_tolerance'
                elif not all(available.values()):
                    reason = 'missing_partner'
                elif any(clean(a) for a in row.get('alternatives',())):
                    reason = 'pair_outscored'
                else:
                    reason = 'pair_not_tested'
            counts[k][reason] += 1
    return counts


def _reserved(fit):
    return {i for row in fit.refinement.trace for i in row.get('reserved',())}


def sources(seed):
    """Change only the conditional local proposals, not the bank or the noise."""
    b,ref,tags = inject(dandi(),seed)
    voltage = sha256(b.raw).hexdigest()
    before = sort_ring(b,innovation=True,sparse=True,neighborhood='overlap',spatial_split=True,compete=True)
    after = production(b)
    reserved = _reserved(after)
    if before.seeds!=tuple(e for e in after.seeds if e.event_id not in reserved):
        raise RuntimeError('primary seed change')
    # Recreate the unpruned peaks without re-projecting post-fit spatial IDs.
    origins = {u.unit_id for d in before.discoveries for u in d.units}
    bank = [(u,c) for u,c in zip(before.units,before.coefficients,strict=True) if u.unit_id in origins]
    raw = _score_proposals(b,*zip(*bank),7.,'reference',before.noise,None)
    if tuple(_select_seeds(b,raw))!=before.seeds:
        raise RuntimeError('could not reproduce the pre-suppression bank')
    peaks = [(u.unit_id,t+b.start) for _,t,u,_,_ in raw]
    if voltage!=sha256(b.raw).hexdigest() or 'gensort.evaluation' in sys.modules:
        raise RuntimeError('input mutation or evaluator import during sorting')
    results = {}
    for name,fit in [('previous',before),('local',after)]:
        pred = trains(fit.refinement.events)
        row = scores(ref,pred,b.clock.rate_hz,tags)
        losses = _cascade(fit,peaks,ref,tags,row['mapping'],b.clock.rate_hz)
        hits = sum(c['hit'] for c in losses.values())
        if hits!=round(row['by_type_recall']['collision']*len(ref)*tags.count('collision')):
            raise RuntimeError('cascade disagrees with one-to-one matching')
        results[name] = dict(row,collision_hits=hits,cascade=losses,
                             sha256=sha256(json.dumps(pred,sort_keys=True).encode()).hexdigest())
    trials = [a for row in after.refinement.trace for a in row.get('alternatives',())
              if a.get('proposal')=='local_pair']
    return dict(seed=seed,voltage_sha256=voltage,primary=len(before.seeds),reserved=len(reserved),
                trials=len(trials),wins=sum(a['won'] for a in trials),results=results)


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
              if a.get('proposal') in ('collision_pair','local_pair')]
    reserved = _reserved(fit)
    if previous.seeds!=tuple(e for e in fit.seeds if e.event_id not in reserved):
        raise RuntimeError('competition must not change primary proposals')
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
        result = {'ring':ring,'motion':motion,'sources':sources}[action](*map(int,args))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
