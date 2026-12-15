"""Reduce redundant proposal atoms, not the discovery record or biological identities."""
from itertools import combinations

import numpy as np

from .burst import history, proposals
from .transfer import integer_kernel


def broad_candidates(block, discoveries, half):
    """Revisit gain-positive rejected clusters in measured, not CMR, voltage.

    The contrast trigger is mandatory: a common excursion cannot open a
    search. A broad pulse must also peak locally in the original view.
    """
    voltage = None
    for group, result in zip(dict.fromkeys(block.group_ids), discoveries, strict=True):
        labels = {d['label'] for d in result.diagnostics
                  if d.get('decision') == 'unstable_or_null' and d['gain'] > d['penalty']}
        if not labels:
            continue
        if voltage is None:
            voltage = block.voltage()
            voltage -= np.median(voltage, axis=0)
            scale = np.median(abs(voltage), axis=0)/.67448975
            if np.any(scale <= 0):
                return
        by_mode = {}
        for trigger in result.candidates:
            if trigger['status'] != 'unassigned' or trigger.get('cluster') not in labels:
                continue
            t = trigger['sample_index']-block.start
            if not half <= t < len(voltage)-half:
                continue
            sign = np.sign(trigger['signed_z'])
            z = sign*voltage[t]/scale
            peak = int(z.argmax())
            if block.group_ids[peak] != group or z[peak] < 5 or np.median(z) < 2:
                continue
            by_mode.setdefault((trigger['cluster'], int(sign)), []).append(t)
        for (label, sign), times in sorted(by_mode.items()):
            # A burst of threshold crossings may not vote multiple times.
            clean = []
            for t in sorted(times):
                if not clean or t-clean[-1] > 2*half:
                    clean.append(t)
            if len(clean) < 8:
                continue
            ticks = np.asarray(clean)
            snippets = voltage[ticks[:, None]+np.arange(-half, half+1)]/scale
            gains = []
            left, right = np.array_split(snippets, 2)
            for train, test in ((left, right), (right, left)):
                # Rank one permits an arbitrary shared pulse and contact
                # loadings. Demand independent evidence for a second mode,
                # not just a large non-uniform synchronous transient.
                u, s, vh = np.linalg.svd(np.median(train, axis=0), full_matrices=False)
                second = s[1]*np.outer(u[:, 1], vh[1])
                both = second + s[0]*np.outer(u[:, 0], vh[0])
                mean = test.mean(axis=0)

                def gain(wave):
                    return float(len(test)*np.sum((mean-.5*wave)*wave))

                gains.append((gain(both), gain(second)))
            # Gaussian voltage savings in marginal noise SD. Charge for
            # time and channel parameters of each additional rank-one term.
            charge = .5*(sum(snippets.shape[1:])-1)*np.log(len(ticks))
            if any(full <= 2*charge or extra <= charge for full, extra in gains):
                continue
            u, s, vh = np.linalg.svd(np.median(snippets, axis=0), full_matrices=False)
            wave = (u[:, :2]*s[:2]) @ vh[:2] * scale
            result.diagnostics.append(dict(kind='broad_support', label=label, sign=sign,
                                           support=len(ticks), held_gains=gains, charge=float(charge)))
            yield result, group, label, sign, ticks, wave


def _burst_trial(pair, trains, valid, rate, voltage, scale, half):
    """Compete separate means with one rank-one, history-scaled mean.

    This is a transductive proposal screen on provisional trigger times. Use
    isolated snippets only, with disjoint early/late development support.
    No CCG-only merge. Nearby rivals go to the joint voltage solve instead.
    """
    lead, follow = pair['lead'], pair['follow']
    merged = pair['merged']
    trial = dict(kind='burst',parents=[lead,follow],cosine=pair['cosine'],
                 counts=pair['directional_counts'],decision='retain')
    if merged.collisions>sum(history(trains,[k],valid,rate).collisions for k in (lead,follow)):
        return trial
    times = np.array([int(m[2]) for m in merged.members])
    short = np.array([m[3] is not None and 2.<=m[3]<=10. for m in merged.members])
    label = np.array([m[0]==follow for m in merged.members])
    # Exclude every window containing another trigger, including other cells.
    all_times = np.sort(np.concatenate(list(trains.values())))
    isolated = np.searchsorted(all_times,times+half,side='right')-np.searchsorted(all_times,times-half)==1
    split = len(valid)//2
    train = isolated & (times+half<split)
    held = isolated & (times-half>=split)
    if any((part & state).sum()<8 for part in (train,held) for state in (short,~short,label,~label)):
        return trial
    lags = np.arange(-half,half+1)
    def snippets(mask):
        return (voltage[times[mask,None]+lags]/scale).reshape(int(mask.sum()),-1)
    y = snippets(train)
    separate = np.stack([y[~label[train]].mean(0),y[label[train]].mean(0)])
    # Least squares with a single attenuating gain: principal direction of
    # the two history means, weighted by their respective support counts.
    counts = np.bincount(short[train].astype(int))
    means = np.stack([y[~short[train]].mean(0),y[short[train]].mean(0)])
    weighted = means*np.sqrt(counts[:,None])
    axis = np.linalg.eigh(weighted@weighted.T)[1][:,-1]/np.sqrt(counts)
    if axis[0]==0 or not .25<=axis[1]/axis[0]<1.:
        return trial
    gain = axis/axis[0]
    joint = gain[:,None]*((gain*counts)@means/np.dot(gain**2,counts))
    def difference(x,mask):
        return float(.5*(np.square(x-separate[label[mask].astype(int)]).sum()
                         -np.square(x-joint[short[mask].astype(int)]).sum()))
    saved = .5*(y.shape[1]-1)*np.log(len(y))
    criterion = difference(y,train)+saved
    prediction = difference(snippets(held),held)
    trial.update(train=int(train.sum()),held=int(held.sum()),relative_gain=float(gain[1]),
                 criterion_gain=float(criterion),held_gain=prediction)
    if criterion>0 and prediction>1.:
        trial['decision'] = 'share_leader_proposals'
    return trial


def _mixture(atom, left, right, counts):
    """Positive bounded two-atom fit against a free extra median template."""
    x = np.stack([left.ravel(),right.ravel()],axis=1)
    gains,_,rank,_ = np.linalg.lstsq(x,atom.ravel(),rcond=None)
    if rank<2 or np.any((gains<.25)|(gains>4.)):
        return None
    # Approximate variance of three independently estimated Gaussian medians.
    # A model-order screen in robust SD units, not a significance test.
    variance = np.pi/2*(1/counts[0]+gains[0]**2/counts[1]+gains[1]**2/counts[2])
    cost = np.square(x@gains-atom.ravel()).sum()/variance
    return float((atom.size-2)*np.log(counts[0])-cost),gains.tolist()


def _compound(a,b,active,waves,trains,scale):
    # Distinct trigger origins of a recurring superposition have near-identical
    # support in time. Require *both* independent primitive footprints elsewhere.
    ta,tb = trains[a],trains[b]
    if min(len(ta),len(tb))*2<max(len(ta),len(tb)):
        return None
    radius = len(waves[a])//4
    j = np.searchsorted(tb,ta)
    before,after = tb[np.maximum(j-1,0)],tb[np.minimum(j,len(tb)-1)]
    offsets = np.where(abs(ta-before)<abs(after-ta),before,after)-ta
    near = abs(offsets)<=radius
    nearby = offsets[near]
    if len(np.unique(ta[near]+nearby))*2<=max(len(ta),len(tb)):
        return None
    delta = int(np.rint(np.median(nearby)))
    grid = np.arange(len(waves[a]))
    overlap = grid[(grid-delta>=0)&(grid-delta<len(grid))]
    wa,wb = waves[a][overlap]/scale,waves[b][overlap-delta]/scale
    if np.sum(wa*wb)<.95*np.linalg.norm(wa)*np.linalg.norm(wb):
        return None
    # A third trigger for the very same waveform is not independent support.
    times = np.sort(np.concatenate([ta,tb]))
    independent = {}
    for k in sorted(active-{a,b}):
        hits = np.searchsorted(times,trains[k]+radius,side='right')-np.searchsorted(times,trains[k]-radius)
        if (hits==0).sum()>=8:
            independent[k] = (waves[k][overlap]/scale,waves[k][overlap-delta]/scale)
    choices = []
    for i,(left,_) in independent.items():
        for k,(_,right) in independent.items():
            if i==k:
                continue
            if np.argmax(abs(left).max(0))==np.argmax(abs(right).max(0)):
                continue
            if abs(np.sum(left*right))>.8*np.linalg.norm(left)*np.linalg.norm(right):
                continue
            fits = [_mixture(atom,left,right,(len(trains[u]),len(trains[i]),len(trains[k])))
                    for u,atom in ((a,wa),(b,wb))]
            if all(f is not None for f in fits):
                choices.append((min(f[0] for f in fits),i,k,[f[1] for f in fits]))
    if not choices:
        return None
    gain,i,k,scales = max(choices)
    return dict(kind='compound',parents=[a,b],offset=delta,nearby=len(nearby),primitives=[i,k],
                criterion_gain=gain,scales=scales,decision='use_superposition' if gain>0 else 'retain')


def _independent(times, other, half, mid):
    """Discovery events outside the other templates' windows, in both halves."""
    t = np.asarray(times)
    nearby = np.sort(other)
    alone = np.searchsorted(nearby,t-half)==np.searchsorted(nearby,t+half,side='right')
    return [int(np.count_nonzero(alone & mask)) for mask in (t<mid,t>=mid)]


def collision_pairs(block, discoveries, units, coefficients):
    """Nominate two local origins for a delayed cross-group superposition.

    Keep the extended atom: even a close additive match is not proof of a
    collision. The joint fit scores both explanations on measured voltage.
    """
    owners = {u.unit_id:i for i,d in enumerate(discoveries) for u in d.units}
    groups = tuple(dict.fromkeys(block.group_ids))
    waves = {u.key:integer_kernel(u,c) for u,c in zip(units,coefficients,strict=True)}
    origins = {}
    compounds = []
    for key,wave in waves.items():
        core = owners[key[0]]
        half = len(wave)//2
        energy = abs(wave)
        t,ch = np.unravel_index(energy.argmax(),wave.shape)
        primary = groups.index(block.group_ids[ch])
        if t==half and primary==core:
            origins.setdefault(core,[]).append(key)
        elif key[1]=='cross-support-1' and t!=half:
            # The largest lobe is displaced from the trigger. A distinct
            # centered peak must also have a local source on another group.
            second = groups.index(block.group_ids[energy[half].argmax()])
            if second!=primary:
                compounds.append((key,primary,second,int(t)-half))
    if not compounds:
        return {}
    times = {u.unit_id:[] for u in units}
    for d in discoveries:
        for event in d.events:
            if event.unit_id in times:
                times[event.unit_id].append(event.sample_index)
    mid = block.start+len(block.raw)//2
    pairs = {}
    for key,first,second,lag in compounds:
        wave = waves[key]
        half = len(wave)//2
        y = wave.ravel()
        best = .95
        for a in origins.get(first,()):
            left = np.zeros_like(wave)
            left[max(lag,0):len(wave)+min(lag,0)] = waves[a][max(-lag,0):len(wave)-max(lag,0)]
            for b in origins.get(second,()):
                x = np.column_stack((left.ravel(),waves[b].ravel()))
                gain,_,rank,_ = np.linalg.lstsq(x,y,rcond=None)
                if rank!=2 or np.any((gain<.25)|(gain>4.)):
                    continue
                cosine = np.linalg.norm(x@gain)/np.linalg.norm(y)
                if cosine<=best:
                    continue
                independent = [_independent(times[i[0]],times[j[0]]+times[key[0]],half,mid)
                               for i,j in ((a,b),(b,a))]
                if min(map(min,independent))>=8:
                    best = cosine
                    pairs[key] = ((a,lag),(b,0))
                    audit = dict(kind='collision_pair',parent=key[0],primitives=[a[0],b[0]],
                                 offsets=[lag,0],cosine=float(best),independent=independent)
        if key in pairs:
            discoveries[owners[key[0]]].diagnostics.append(audit)
    return pairs


def proposal_bank(block, discovery):
    """Return indices for matched filtering. Preserve P1 events and alternatives."""
    units = discovery.units
    if len(units)<2:
        return range(len(units)),[]
    trains = {u.unit_id:[] for u in units}
    for e in discovery.events:
        trains[e.unit_id].append(e.sample_index-block.start)
    trains = {k:np.asarray(v) for k,v in trains.items()}
    waves = {u.unit_id:integer_kernel(u,c)[1:-1] for u,c in zip(units,discovery.coefficients,strict=True)}
    valid = block.valid.all(axis=1)
    rate = block.clock.rate_hz
    pairs,dropped = proposals(trains,waves,{u.unit_id:u.group_ids for u in units},valid,rate)
    active = set(trains)
    locked = set()
    audit = []
    if dropped:
        audit.append(dict(kind='burst',outside_budget=dropped))
    scale = discovery.noise['scale']
    if pairs:
        voltage = block.voltage()
        early = voltage[:len(valid)//2]
        voltage -= np.median(early,axis=0)
        early_scale = np.median(abs(early),axis=0)/.67448975
        if np.any(early_scale<=1e-9):
            return range(len(units)),[dict(kind='burst',decision='insufficient_scale')]
        for pair in pairs:
            if any(k not in active or k in locked for k in pair['ordered_pair']):
                continue
            trial = _burst_trial(pair,trains,valid,rate,voltage,early_scale,len(waves[pair['lead']])//2)
            audit.append(trial)
            if trial['decision']=='share_leader_proposals':
                active.remove(pair['follow'])
                locked.add(pair['lead'])
    # Avoid an unbounded four-way search. Larger banks retain the P1 atoms.
    if len(active)>16:
        audit.append(dict(kind='compound',decision='outside_budget'))
    elif len(active)>=4:
        for a,b in combinations(sorted(active-locked),2):
            if a not in active or b not in active or a in locked or b in locked:
                continue
            trial = _compound(a,b,active,waves,trains,scale)
            if trial:
                audit.append(trial)
                if trial['decision']=='use_superposition':
                    active.difference_update((a,b))
                    locked.update(trial['primitives'])
    return [i for i,u in enumerate(units) if u.unit_id in active],audit
