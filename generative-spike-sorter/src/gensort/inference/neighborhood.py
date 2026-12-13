"""Cross-group diagnostics and paired conditional prediction on independent segments."""
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import torch

from .burst import history
from .waveform import fit_waveforms
from ..model import fit_coefficients


def _clip(x):
    z = x-np.median(x,axis=0)
    cap = np.maximum(1e-8,6*np.median(abs(z),axis=0))
    return np.clip(z,-cap,cap)


def _correlation(a,b):
    return (a.T@b/np.maximum(np.outer(np.linalg.norm(a,axis=0),np.linalg.norm(b,axis=0)),1e-12)).tolist()


def neighborhoods(block, trains, predictions, clean, *, half=8, limit=8):
    """One provisional train and its local prediction per group, on a common clock."""
    if block.start or block.clock.rate_hz is None or limit<1 or half<2:
        raise ValueError('expected regular segment and positive budgets')
    y = block.voltage()
    valid = block.valid.all(axis=1)
    if clean.shape!=valid.shape or clean.dtype!=bool:
        raise ValueError('invalid clean intervals')
    total = sum(predictions.values())
    if total.shape!=y.shape or not np.isfinite(total).all():
        raise ValueError('expected full-domain prediction')
    residual = y-total
    # First differences with both samples observed. Never bridge excluded intervals.
    gaps = np.r_[0,np.cumsum(~(clean & valid))]
    dif = np.diff(residual,axis=0)
    high = np.diff(y,axis=0,prepend=y[:1])
    cols = {g:np.flatnonzero(np.array(block.group_ids)==g) for g in trains}
    candidates = []
    for a,b in combinations(sorted(trains),2):
        corr = {}
        for lag in (0,1,-1,50):
            h = abs(lag)
            rows = np.flatnonzero(gaps[2+h:]==gaps[:len(gaps)-2-h])
            if len(rows)<128:
                raise ValueError('insufficient clean correlation support')
            x = _clip(dif[rows+max(-lag,0)][:,cols[a]])
            z = _clip(dif[rows+max(lag,0)][:,cols[b]])
            corr[lag] = dict(count=len(rows),matrix=_correlation(x,z))
        triggers = []
        for g,other in ((a,b),(b,a)):
            time = np.floor(np.asarray(trains[g])+.5).astype(int)
            time = time[(time>half)&(time+half<len(y))]
            index = time[:,None]+np.arange(-half,half+1)
            index = index[valid[index].all(axis=1)&valid[index[:,0]-1]]
            if len(index)<8:
                break
            window = np.ix_(np.arange(len(y)),cols[other])
            stats = {k:v[window][index].mean(axis=0).tolist() for k,v in
                     [('voltage_uv',y),('difference_uv',high),('model_uv',total),('residual_uv',residual),
                      ('leave_trigger_out_uv',residual+predictions[g])]}
            triggers.append(dict(group=g,channels=[block.channel_ids[i] for i in cols[other]],n=len(index),**stats))
        if len(triggers)!=2:
            continue
        strength = max(float(np.max(abs(np.array(corr[i]['matrix'])))) for i in (0,1,-1))
        footprint = min(float(np.linalg.norm(d['difference_uv'])) for d in triggers)
        shifted = float(np.max(abs(np.array(corr[50]['matrix']))))
        if strength>shifted+.1 or footprint>3.:
            version = sha256(json.dumps([block.clock.clock_id,block.clock.segment_id,block.channel_ids,
                                         block.group_ids,a,b,half,corr,triggers],sort_keys=True).encode()).hexdigest()
            candidates.append(dict(pair=(a,b),version=version,correlation=corr,triggers=triggers,
                                   strength=strength,footprint_uv=footprint,filter='first difference'))
            candidates.sort(key=lambda p:(-p['strength'],-p['footprint_uv'],p['pair']))
            del candidates[limit:]
    return candidates


def _union(trains,pair):
    return np.unique(np.concatenate([trains[g] for g in pair]))


def compare(train, held, noise, proposal, train_times, held_times, *, half=8):
    """Fit only on training. Held-out triggers must come from an independent witness.

    Shared train is the union of exactly coincident clock samples. Nonzero-lag
    collisions are never erased. Original trains and proposals remain unchanged.
    """
    if (train.channel_ids!=held.channel_ids or train.group_ids!=held.group_ids
            or train.clock.rate_hz!=held.clock.rate_hz or train.clock.segment_id==held.clock.segment_id
            or train.start or held.start):
        raise ValueError('need independent synchronized development segments')
    pair = proposal['pair']
    rate = train.clock.rate_hz
    times = _union(train_times,pair)
    cols = np.isin(train.group_ids,pair)
    y = train.voltage()
    valid = train.valid.all(axis=1)
    def initial(t):
        rows = np.floor(t+.5).astype(int)[:,None]+np.arange(-half,half+1)
        if rows.min()<0 or rows.max()>=len(y) or not valid[rows].all():
            raise ValueError('insufficient waveform support')
        return y[rows].mean(axis=0)
    shared = initial(times)
    shared[:,~cols] = 0
    independent = [initial(np.asarray(train_times[g])) for g in pair]
    for g,v in zip(pair,independent):
        v[:,np.array(train.group_ids)!=g] = 0.
    def schedules(block,trains):
        good = block.valid.all(axis=1)
        separate = [history(trains,[g],good,rate) for g in pair]
        union = history({'union':_union(trains,pair)},['union'],good,rate)
        return separate,[union]
    separate,union = schedules(train,train_times)
    test_sep,test_union = schedules(held,held_times)
    evidence = {}
    def score(name,block,prediction,cost=0.):
        obj = noise.condition(block.valid)
        value = obj.loss(torch.from_numpy(block.voltage()),prediction).item()
        evidence.setdefault(name,{})['train' if block is train else 'held'] = value+cost
    for name, waves, fit_h, test_h in [('shared',[shared],union,test_union),('distinct_overlap',independent,separate,test_sep)]:
        initial_uv = np.stack([fit_coefficients(v) for v in waves])
        fitted = fit_waveforms(train,noise,fit_h,initial_uv,burst=False)
        complexity = .5*initial_uv.size*np.log(len(y))
        score(name,train,fitted.predict(train.clock,fit_h)[0],complexity)
        score(name,held,fitted.predict(held.clock,test_h)[0])
        evidence[name].update(version=fitted.version,penalty=float(complexity),fit=fitted.trace)
        if name=='shared':
            # Equal physical weights: the common-reference alternative has one time course.
            common = fitted.coefficients.mean(axis=2,keepdims=True)
            from dataclasses import replace
            artifact = replace(fitted,coefficients=np.broadcast_to(common,fitted.coefficients.shape))
            score('common',train,artifact.predict(train.clock,fit_h)[0],.5*common.size*np.log(len(y)))
            score('common',held,artifact.predict(held.clock,test_h)[0])
    for block in (train,held):
        score('null',block,torch.zeros(block.raw.shape,dtype=torch.float64))
    # Perfect synchrony with no independent triggers is not identifiable.
    exclusive = [len(set(train_times[g])-set(train_times[h])) for g,h in (pair,pair[::-1])]
    compatible = all(np.linalg.norm(shared[:,np.array(train.group_ids)==g])>3 for g in pair)
    wins = all(evidence['shared'][part]+1.<min(v[part] for k,v in evidence.items() if k!='shared')
               for part in ('train','held'))
    collisions = union[0].collisions+test_union[0].collisions
    accepted = bool(wins and compatible and not collisions and min(exclusive)>=4)
    return dict(parent_groups=pair,neighborhood=proposal['version'],exclusive=exclusive,collisions=collisions,
                decision='shared_candidate' if accepted else 'retain_distinct_or_unresolved',scores=evidence,
                rollback={k:np.asarray(train_times[k]).tolist() for k in pair},score_type='uncalibrated')
