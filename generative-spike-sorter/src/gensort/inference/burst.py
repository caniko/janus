"""One segment at a time. Correlation nominates, never merges, unit IDs."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class History:
    # Each entry: source unit, index in source train, position, previous ISI in ms.
    members: tuple
    collisions: int


def history(trains, keys, valid, rate):
    if valid.ndim!=1 or valid.dtype!=bool or not np.isfinite(rate) or rate<=0:
        raise ValueError('expected exposure vector and positive rate')
    missing = np.r_[0,np.cumsum(~valid)]
    sequence = sorted((float(t),k,i) for k in keys for i,t in enumerate(trains[k]))
    members = []
    collisions = 0
    prev = None
    for t,k,i in sequence:
        if not 0<=t<len(valid) or not valid[int(t)]:
            raise ValueError('event outside observed interval')
        isi = None
        if prev is not None and missing[int(prev)]==missing[int(t)]:
            isi = (t-prev)*1000/rate
            collisions += int(isi<1.)
        members.append((k,i,t,isi))
        prev = t
    return History(tuple(members),collisions)


def alignment(a,b):
    if a.shape!=b.shape or a.ndim!=2 or len(a)<5 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('expected aligned lag by physical channel waveforms')
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    if not norm:
        return 0.,0
    choices = [(float(np.sum(a[max(0,s):len(a)+min(0,s)]*b[max(0,-s):len(b)-max(0,s)])/norm),s)
               for s in (0,-1,1,-2,2)]
    return max(choices,key=lambda x:x[0])


def _ccg(a,b,valid,rate):
    edges = np.arange(-20.25,20.5,.5)*rate/1000
    exposure = np.zeros(81)
    counts = np.zeros(81,dtype=int)
    observed = np.r_[0,np.cumsum(valid)]
    for t in a:
        bounds = t+edges
        counts += np.diff(np.searchsorted(b,bounds))
        exposure += np.diff(observed[np.clip(np.ceil(bounds).astype(int),0,len(valid))])/rate
    return counts,exposure


def proposals(trains, waveforms, groups, valid, rate, *, limit=32):
    """One common physical channel grid. No topology change or probability output."""
    if type(limit)!=int or limit<1:
        raise ValueError('positive cache budget required')
    for key, times in trains.items():
        if np.any(np.diff(times)<0):
            raise ValueError('unsorted train')
        history(trains,(key,),valid,rate)
    selected = []
    eligible = 0
    for a,b in combinations(sorted(trains),2):
        if groups[a]!=groups[b] or min(len(trains[a]),len(trains[b]))<8:
            continue
        cosine, shift = alignment(waveforms[a],waveforms[b])
        if cosine<.85:
            continue
        counts, exposure = _ccg(trains[a],trains[b],valid,rate)
        rates = np.divide(counts,exposure,out=np.zeros_like(exposure),where=exposure>0)
        # Bins centered at +/- 2, 2.5, ..., 10 ms. Require support in both directions.
        windows = [slice(44,61),slice(20,37)]
        if any(exposure[w].min()<=0 for w in windows):
            continue
        peaks = [float(rates[w].max()) for w in windows]
        i = int(peaks[1]>peaks[0])
        w = windows[i]
        peak = int(counts[w][rates[w].argmax()])
        if peak<6 or peaks[i]<3*peaks[1-i]:
            continue
        eligible += 1
        lead, follow = (b,a) if i else (a,b)
        selected.append(dict(lead=lead,follow=follow,cosine=cosine,shift_b_to_a=shift,
                             ccg_ab=counts.tolist(),exposure_s=exposure.tolist(),peak_hz=peaks[i],
                             directional_counts=[int(counts[s].sum()) for s in windows],
                             status='unresolved',ordered_pair=(a,b)))
        selected.sort(key=lambda p:(-p['peak_hz'],-p['cosine'],p['ordered_pair']))
        del selected[limit:]
    for pair in selected:
        pair['merged'] = history(trains,pair['ordered_pair'],valid,rate)
    return selected, eligible-len(selected)
