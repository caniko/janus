"""DANDI 000115: real-background ring ablation and conditional P3 drift challenge."""
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
import sys

import numpy as np
from scipy.optimize import minimize
import torch

from benchmark_cpu import comparator, lupin, scores
from collision_audit import trains
from gensort.inference import cross_time
from gensort.inference.mechanics import deformation
from gensort.inference.motion import fit_relative, spline, translation
from gensort.inference.quadratic import compile_component
from gensort.inference.refine import refine
from gensort.inference.transfer import _score_proposals, _select_seeds, matched_seeds
from gensort.inference.wideband import _local_partners, production, sort_ring, spike_band
from gensort.objective import HISTORY, Noise
from real_qualification import dandi


def inject(block, seed, *, period=60):
    """Two converging spatial footprints, each visible on both tetrodes."""
    rng = np.random.default_rng(seed)
    fs = block.clock.rate_hz
    y = block.voltage()
    truth = {'a':[], 'b':[]}
    tags = []
    for i, t in enumerate(np.arange(.1, len(y)/fs-.1, .080)):
        kind = ('isolated','burst','collision')[i%3]
        # Approach the boundary and then separate. Distinct second lobes.
        cross = .25 + .55*np.sin(np.pi*t/period)**2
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


def _cascade(fit, peaks, ref, tags, mapping, rate, *, contests=None):
    """Partition misses on the two injected trains, after fixing the output mapping."""
    roots = {child:d['parent'] for r in fit.discoveries for d in r.diagnostics
             if d.get('kind')=='spatial_modes' for child in d['children']}
    parents = {k:roots.get(u,u) for k,u in mapping.items()}
    if set(parents)!=set(ref) or len(set(parents.values()))!=2:
        raise ValueError('loss attribution needs two mapped, distinct template origins')
    if contests is not None:
        units = {e.event_id:e.unit_id for e in fit.seeds}
        compounds = {d['parent'] for r in fit.discoveries for d in r.diagnostics
                     if d.get('kind')=='collision_pair' and set(d['primitives'])==set(parents.values())}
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
        # All seeds in this short window share one component.
        joint = all(available.values())
        if joint:
            row = next(trace[i] for keys in available.values() for i in keys)
            mask = [clean(a) for a in row.get('alternatives',())]
        missed = 0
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
                elif not joint:
                    reason = 'missing_partner'
                elif any(mask):
                    reason = 'pair_outscored'
                    missed += 1
                else:
                    reason = 'pair_not_tested'
            counts[k][reason] += 1
        if contests is not None and joint and any(mask):
            local = {i for i in row['ids'] if lo<=centers[i]<=hi}
            compound = {i for i in local if units[i] in compounds}
            contests.append((row,np.array(mask),missed,local,compound))
    return counts


def _reserved(fit):
    return {i for row in fit.refinement.trace for i in row.get('reserved',())}


def _primary_peaks(b,fit):
    # Recreate the unpruned peaks without re-projecting post-fit spatial IDs.
    origins = {u.unit_id for d in fit.discoveries for u in d.units}
    bank = [(u,c) for u,c in zip(fit.units,fit.coefficients,strict=True) if u.unit_id in origins]
    raw = _score_proposals(b,*zip(*bank),7.,'reference',fit.noise,None)
    reserved = _reserved(fit)
    if tuple(_select_seeds(b,raw))!=tuple(e for e in fit.seeds if e.event_id not in reserved):
        raise RuntimeError('could not reproduce the pre-suppression bank')
    return [(u.unit_id,t+b.start) for _,t,u,_,_ in raw]


def sources(seed):
    """Change only the conditional local proposals, not the bank or the noise."""
    b,ref,tags = inject(dandi(),seed)
    voltage = sha256(b.raw).hexdigest()
    before = sort_ring(b,innovation=True,sparse=True,neighborhood='overlap',spatial_split=True,compete=True)
    after = production(b)
    reserved = _reserved(after)
    if before.seeds!=tuple(e for e in after.seeds if e.event_id not in reserved):
        raise RuntimeError('primary seed change')
    peaks = _primary_peaks(b,before)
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


_COST = 12.
_EPS = 1e-6


def _restart(evaluate, x, recorded, stats):
    """Reproduce the production solve, then separate iteration budget from phase."""
    bounds = [(t-1,t+1) if i%2==0 else (.25,4.) for i,t in enumerate(x)]
    phases = [(evaluate(x)[0],x)]
    for shift in (-.5,.5):
        trial = x.copy()
        trial[::2] += shift
        phases.append((evaluate(trial)[0],trial))
    phases.sort(key=lambda t:t[0])
    if len(x)>2:
        order = 2*np.argsort(x[::2],kind='stable')
        for shift in (-.75,.75):
            trial = x.copy()
            trial[order[::2]] += shift
            trial[order[1::2]] -= shift
            phases.append((evaluate(trial)[0],trial))

    def solve(phase,limit):
        value,t = phase
        r = minimize(evaluate,t,method='L-BFGS-B',jac=True,bounds=bounds,
                     options={'maxiter':limit,'maxls':12,'ftol':1e-12})
        if np.isfinite(r.fun) and r.fun<value:
            value = float(r.fun)
        return value,r.success

    initial,done = solve(phases[0],16)
    if not math.isclose(initial,recorded,rel_tol=0.,abs_tol=_EPS):
        raise RuntimeError(f'production score mismatch: {initial} vs {recorded}')
    stats['reproduced'] += 1
    stats['unfinished_16'] += int(not done)
    longer,done = (initial,done) if done else solve(phases[0],64)
    stats['unfinished_64'] += int(not done)
    longer = min(recorded,longer)
    best = longer
    for phase in phases[1:]:
        value,done = solve(phase,64)
        stats['extra_starts'] += 1
        stats['unfinished_extra'] += int(not done)
        best = min(best,value)
    stats['improved_longer'] += int(longer<recorded-_EPS)
    stats['improved_extra'] += int(best<longer-_EPS)
    return recorded,longer,best


def _replay(b,fit):
    """No reference input. Freeze even the conditional proposals, not just the bank."""
    pairs = [set(d['primitives']) for r in fit.discoveries for d in r.diagnostics
             if d.get('kind')=='collision_pair']
    seeds = {e.event_id:e for e in fit.seeds}
    bank = {u.key:(u,c) for u,c in zip(fit.units,fit.coefficients,strict=True)}
    radius = len(fit.coefficients[0])//2+3
    y = torch.from_numpy(b.voltage())
    cache,profiles = {},{}
    stats = Counter()
    for row in fit.refinement.trace:
        alternatives = row.get('alternatives',())
        if not any(pair.issubset(seeds[i].unit_id for i in a['ids'])
                   for a in alternatives for pair in pairs):
            continue
        ids = row['ids']
        group = [seeds[i] for i in ids]
        # Reserved partners are at the end of the trace, not in time order.
        start = min(e.sample_index for e in group)-radius-HISTORY
        stop = max(e.sample_index for e in group)+radius+1+HISTORY
        sl = slice(start-b.start,stop-b.start)
        obj = fit.noise.condition(b.valid[sl])
        target = next(obj.whiten(y[sl]))
        compiled = compile_component(group,bank,cache,fit.noise,target,start,obj.normalization)
        if compiled is None:
            raise RuntimeError('component exceeds quadratic workspace')
        index = {i:j for j,i in enumerate(ids)}
        seed = np.array([[e.sample_index+e.fractional_offset-start,e.amplitude_rel] for e in group])
        losses = []
        for a in alternatives:
            ix = [index[i] for i in a['ids']]
            if ix:
                losses.append(_restart(compiled(ix,_COST),seed[ix].ravel(),a['score'],stats))
            else:
                losses.append((a['score'],)*3)
        costs = np.array(losses).T
        if abs(costs[0].min()-row['after'])>_EPS:
            raise RuntimeError('incumbent missing from trace')
        profiles[ids[0]] = costs
    return profiles,stats


def _lower_cost(data, sizes, clean):
    """Can any clean line beat every rival at a common charge in [0,12)?"""
    for i in np.flatnonzero(clean):
        # data[i] + c*sizes[i] + eps < data[j] + c*sizes[j]
        diff = sizes[i]-sizes[~clean]
        gap = data[~clean]-data[i]-_EPS
        if np.any(gap[diff==0]<=0):
            continue
        low = np.max(gap[diff<0]/diff[diff<0],initial=0.)
        high = np.min(gap[diff>0]/diff[diff>0],initial=_COST)
        if low<high:
            return True
    return False


def _outcomes(contests,profiles):
    transitions,losses,rivals = Counter(),Counter(),Counter()
    gaps = []
    direct = Counter()
    for row,clean,missed,local,compound in contests:
        costs = profiles[row['ids'][0]]
        margin = costs[:,clean].min(axis=1)-costs[:,~clean].min(axis=1)
        states = ['pair' if m < -_EPS else 'rival' if m > _EPS else 'tie' for m in margin]
        transitions['/'.join(states)] += 1
        if not missed:
            continue
        final = costs[-1]
        sizes = np.array([len(a['ids']) for a in row['alternatives']])
        data = final-_COST*sizes
        rival = np.where(clean,np.inf,final).argmin()
        gain = data[rival]-data[clean].min()
        gaps.extend([(margin[0],margin[2],gain)]*missed)
        if states[0]=='pair':
            raise RuntimeError('outscored pair has a winning score')
        if states[0]=='tie':
            reason = 'baseline_tie'
        elif states[2]=='pair':
            reason = 'longer' if states[1]=='pair' else 'extra_starts'
        elif states[2]=='tie':
            reason = 'final_tie'
        elif data[clean].min()<data[~clean].min()-_EPS:
            reason = 'zero_cost_sufficient'
        elif _lower_cost(data,sizes,clean):
            reason = 'intermediate_cost_only'
        elif gain>_EPS:
            reason = 'beats_winner_data_only'
        else:
            reason = 'no_data_advantage'
        losses[reason] += missed
        rivals[str(sizes[rival])] += missed
        # Separate the cost of the second atom from changes in distant neighbors.
        pair = np.where(clean,final,np.inf).argmin()
        left = set(row['alternatives'][pair]['ids'])
        right = set(row['alternatives'][rival]['ids'])
        if left-local==right-local and len(right & local)==1 and right & compound:
            direct[reason] += missed
    return dict(contests=len(contests),transitions=transitions,outscored_events=sum(losses.values()),
                attribution=losses,rival_atoms=rivals,direct_compound_swaps=direct,
                median_gap_before_after_and_data_gain=np.median(gaps,axis=0).tolist() if gaps else [])


def starts(seed):
    """Diagnostic, not new predictions: re-fit every competitor before scoring."""
    b,ref,tags = inject(dandi(),seed)
    voltage = sha256(b.raw).hexdigest()
    fit = production(b)
    pred = trains(fit.refinement.events)
    profiles,stats = _replay(b,fit)
    peaks = _primary_peaks(b,fit)
    if voltage!=sha256(b.raw).hexdigest() or 'gensort.evaluation' in sys.modules:
        raise RuntimeError('input mutation or evaluator import during sorting')
    mapping = scores(ref,pred,b.clock.rate_hz,tags)['mapping']
    contests = []
    cascade = _cascade(fit,peaks,ref,tags,mapping,b.clock.rate_hz,contests=contests)
    result = _outcomes(contests,profiles)
    if result['outscored_events']!=sum(c['pair_outscored'] for c in cascade.values()):
        raise RuntimeError('incomplete replay coverage')
    return dict(seed=seed,voltage_sha256=voltage,components=len(profiles),optimization=stats,
                sha256=sha256(json.dumps(pred,sort_keys=True).encode()).hexdigest(),
                mapping=mapping,cascade=cascade,**result)


def _transfer(train,test):
    """Freeze discovery, calibration, temporal curves and noise on another acquisition span."""
    fit = sort_ring(train,innovation=True,sparse=True,neighborhood='overlap',compete=True,local_pairs=True)
    units,coeff = list(fit.units),list(fit.coefficients)
    keys = {u.unit_id:u.key for u in units}
    pairs = {keys[d['parent']]:tuple((keys[k],lag) for k,lag in zip(d['primitives'],d['offsets'],strict=True))
             for r in fit.discoveries for d in r.diagnostics if d.get('kind')=='collision_pair'}
    curves,_ = cross_time.estimate(train,fit.discoveries,units,coeff,pairs,fit.refinement.events)
    seeds = matched_seeds(test,units,coeff,noise=fit.noise,calibration=train)
    partners = _local_partners(test,fit.discoveries,units,coeff,fit.noise,seeds,pairs,calibration=train)
    seeds.extend(partners.values())
    seeds.sort(key=lambda e:(e.sample_index,e.key))
    result = refine(test,fit.noise,units,coeff,seeds,hypotheses=4,iterations=16,backend='quadratic',
                    sparse=True,pairs=pairs,reserved={e.event_id:i for i,e in partners.items()})
    static = replace(fit,seeds=tuple(seeds),refinement=result)
    updated = cross_time.rescore(test,fit.noise,units,coeff,seeds,result,pairs,curves,set())
    return static,replace(static,units=tuple(units),coefficients=tuple(coeff),refinement=updated)


def temporal(seed, held_out=0):
    source = dandi()
    if held_out:
        if held_out==1:
            # Split raw first. Each half has a separate filter, clock and jitter.
            n = len(source.raw)//2
            train,_,_ = inject(replace(source,raw=source.raw[:n],valid=source.valid[:n]),seed,period=30)
            b,ref,tags = inject(replace(source,start=n,raw=source.raw[n:],valid=source.valid[n:]),seed+1,period=30)
        elif held_out==2:
            other = dandi(following=True)
            if abs(other.clock.origin_s-source.clock.origin_s-60)>.5/source.clock.rate_hz:
                raise ValueError('expected consecutive one-minute acquisitions')
            train,_,_ = inject(source,seed)
            b,ref,tags = inject(other,seed+1)
        else:
            raise ValueError('use 0 for replay, 1 for the half split or 2 for the next minute')
        calibration = sha256(train.raw).hexdigest()
        voltage = sha256(b.raw).hexdigest()
        static,updated = _transfer(train,b)
        if calibration!=sha256(train.raw).hexdigest():
            raise RuntimeError('calibration mutation')
    else:
        b,ref,tags = inject(source,seed)
        calibration = voltage = sha256(b.raw).hexdigest()
        static = production(b)
        updated = production(b,varying_cross=True)
    if voltage!=sha256(b.raw).hexdigest() or 'gensort.evaluation' in sys.modules:
        raise RuntimeError('input mutation or evaluator import during sorting')
    if static.seeds!=updated.seeds or any(not np.array_equal(getattr(static.noise,k),getattr(updated.noise,k))
                                         for k in ('phi','covariance','coordinates')):
        raise RuntimeError('changed seed bank or innovation model')
    def beam(row):
        return row['ids'],row.get('reserved'),[(a['ids'],a.get('proposal')) for a in row.get('alternatives',())]
    changed = {}
    for left,right in zip(static.refinement.trace,updated.refinement.trace,strict=True):
        if beam(left)!=beam(right):
            raise RuntimeError('candidate subsets changed')
        if right.get('cross_time'):
            changed[left['ids'][0]] = right
        elif left!=right:
            raise RuntimeError('unexpected change outside replay')
    results = {}
    for name,fit in [('static',static),('varying',updated)]:
        bank = {u.key:u for u in fit.units}
        for e in fit.refinement.events:
            e.validate(b.clock,bank[e.key])
        pred = trains(fit.refinement.events)
        row = scores(ref,pred,b.clock.rate_hz,tags)
        hits = round(row['by_type_recall']['collision']*len(ref)*tags.count('collision'))
        results[name] = dict(row,collision_hits=hits,sha256=sha256(json.dumps(pred,sort_keys=True).encode()).hexdigest())
    contests = []
    _cascade(static,[],ref,tags,results['static']['mapping'],b.clock.rate_hz,contests=contests)
    transitions = Counter()
    def outcome(row,mask):
        return 'pair' if any(ok and sorted(a['ids'])==row['selected']
                             for a,ok in zip(row['alternatives'],mask,strict=True)) else 'rival'
    for row,mask,*_ in contests:
        other = changed.get(row['ids'][0],row)
        transitions[outcome(row,mask)+'/'+outcome(other,mask)] += 1
    return dict(seed=seed,held_out=bool(held_out),calibration_sha256=calibration,voltage_sha256=voltage,
                test_start_s=b.clock.origin_s,seconds=b.clock.length/b.clock.rate_hz,
                candidates=len(static.seeds),trials=sum(len(r.get('alternatives',())) for r in static.refinement.trace),
                rescored_components=len(changed),collision_events=len(ref)*tags.count('collision'),
                rescored_contests=sum(r['ids'][0] in changed for r,*_ in contests),transitions=transitions,
                profile_gain=sum(r['static_loss']-r['after'] for r in changed.values()),
                curves=[d for r in updated.discoveries for d in r.diagnostics if d.get('kind')=='cross_time'],
                results=results)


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
        result = {'ring':ring,'motion':motion,'sources':sources,'starts':starts,
                  'temporal':temporal}[action](*map(int,args))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
