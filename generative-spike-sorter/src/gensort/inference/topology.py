"""Bounded local partition search. Inputs are candidate trains, not class labels.

Each leaf retains its original sample coordinates and IDs through every trial.
A split reverses a merge of leaves; no unrestricted waveform per spike.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .burst import history, proposals
from .neighborhood import compare, neighborhoods
from .waveform import fit_waveforms
from ..model import fit_coefficients


@dataclass(frozen=True)
class State:
    partition: tuple
    dictionary: object
    score: float
    held: float
    audit: dict


def schedules(block, trains, partition):
    return [history(trains,keys,block.valid.all(axis=1),block.clock.rate_hz) for keys in partition]


def _mean(y,times,half):
    rows = np.floor(np.asarray(times)+.5).astype(int)[:,None]+np.arange(-half,half+1)
    if len(rows)<8 or rows.min()<0 or rows.max()>=len(y) or not np.isfinite(y[rows]).all():
        raise ValueError('incomplete training snippets')
    return y[rows].mean(axis=0)


def joint_fit(train, validation, noise, trains, witnesses, groups, clean, *, half=8, sweeps=3, budget=8, initial=None):
    """Use development validation for selection, never an evaluation partition.

    Cross proposals require one local candidate per acquisition group. Each
    comparison refits the full multichannel sum, including unrelated overlaps.
    """
    if (train.clock.segment_id==validation.clock.segment_id or train.clock.rate_hz!=validation.clock.rate_hz
            or train.channel_ids!=validation.channel_ids or train.group_ids!=validation.group_ids
            or train.start or train.stop!=train.clock.length or not set(groups.values())<=set(train.group_ids)
            or validation.start or validation.stop!=validation.clock.length or sweeps<1 or budget<1
            or set(trains)!=set(witnesses) or set(groups)!=set(trains) or not trains):
        raise ValueError('invalid joint comparison')
    keys = sorted(trains)
    y = train.voltage()
    waves = {k:_mean(y,trains[k],half) for k in keys}
    training = noise.condition(train.valid)
    development = noise.condition(validation.valid)
    actual = torch.from_numpy(y)
    withheld = torch.from_numpy(validation.voltage())
    partition = tuple((k,) for k in keys) if initial is None else initial
    if sorted(k for cluster in partition for k in cluster)!=keys:
        raise ValueError('partition must cover each leaf once')
    cross = []
    cross_pairs = set()
    if len(set(groups.values()))>1:
        if len(set(groups.values()))!=len(keys):
            raise ValueError('select one train per group for cross comparison')
        local = {}
        train_groups = {groups[k]:trains[k] for k in keys}
        val_groups = {groups[k]:witnesses[k] for k in keys}
        inverse = {groups[k]:k for k in keys}
        for k in keys:
            h = schedules(train,trains,[(k,)])
            fit = fit_waveforms(train,noise,h,fit_coefficients(waves[k])[None],burst=False)
            pred = fit.predict(train.clock,h)[0].numpy()
            pred[:,np.array(train.group_ids)!=groups[k]] = 0.
            local[groups[k]] = pred
        for pair in neighborhoods(train,train_groups,local,clean,half=half,limit=budget):
            trial = compare(train,validation,noise,pair,train_groups,val_groups,half=half)
            cross.append(trial)
            if trial['decision']=='shared_candidate':
                cross_pairs.add(tuple(sorted(inverse[g] for g in pair['pair'])))
        if any(tuple(sorted(pair)) not in cross_pairs for part in partition for pair in combinations(part,2)):
            raise ValueError('initial shared identity lacks joint evidence')

    def layout(block,times,parts):
        result = []
        for part in parts:
            if len({groups[k] for k in part})>1:
                union = np.unique(np.concatenate([times[k] for k in part]))
                result.append(history({'union':union},['union'],block.valid.all(axis=1),block.clock.rate_hz))
            else:
                result.extend(schedules(block,times,[part]))
        return result

    def evaluate(parts):
        h = layout(train,trains,parts)
        hv = layout(validation,witnesses,parts)
        start = np.stack([fit_coefficients(_mean(y,[m[2] for m in unit.members],half)) for unit in h])
        fit = fit_waveforms(train,noise,h,start)
        prediction = fit.predict(train.clock,h)[0]
        dev = fit.predict(validation.clock,hv)[0]
        params = start.size+len(parts)-len(fit.trace['unsupported_depth'])
        complexity = float(.5*params*np.log(training.scored))
        collisions = sum(unit.collisions for unit in h)
        nll = float(training.loss(actual,prediction))
        held = float(development.loss(withheld,dev))
        score = nll+complexity+12*collisions
        audit = dict(partition=parts,fit=fit.trace,version=fit.version,complexity=complexity,
                     collisions=collisions,validation_collisions=sum(unit.collisions for unit in hv),
                     attenuation=fit.attenuation.tolist(),training_nll=nll,criterion=score,validation_nll=held)
        return State(parts,fit,score,held,audit)

    state = evaluate(partition)
    trace = [dict(action='initial',accepted=True,**state.audit)]
    for _ in range(sweeps):
        nominations, dropped = proposals(trains,waves,groups,train.valid.all(axis=1),train.clock.rate_hz,limit=budget)
        edges = {p['ordered_pair'] for p in nominations} | cross_pairs
        neighbors = []
        parts = state.partition
        for part in parts:
            if len(part)>1:
                neighbors.append(('split',tuple(sorted([c for c in parts if c!=part]+[(k,) for k in part]))))
        for a,b in combinations(parts,2):
            # A-B and B-C evidence does not establish A-C identity.
            if all(tuple(sorted((i,j))) in edges for i in a for j in b):
                neighbors.append(('merge',tuple(sorted([c for c in parts if c not in (a,b)]+[tuple(sorted(a+b))]))))
            for source,target in ((a,b),(b,a)):
                if len(source)<2:
                    continue
                for leaf in source:
                    if all(tuple(sorted((leaf,k))) in edges for k in target):
                        rest = [c for c in parts if c not in (a,b)]
                        rest.append(tuple(k for k in source if k!=leaf))
                        rest.append(tuple(sorted(target+(leaf,))))
                        neighbors.append(('reassign',tuple(sorted(rest))))
        best, winner = state, None
        for action,candidate in neighbors[:budget]:
            trial = evaluate(candidate)
            safe = (action=='split' or (trial.audit['collisions']<=state.audit['collisions']
                                       and trial.audit['validation_collisions']<=state.audit['validation_collisions']))
            trace.append(dict(action=action,parents=parts,accepted=False,rollback=state.dictionary.version,
                              truncated=dropped+max(0,len(neighbors)-budget),**trial.audit))
            if safe and trial.score<best.score-1e-6 and trial.held<state.held-1.:
                best,winner = trial,trace[-1]
        if winner is None:
            return state,dict(trace=trace,cross=cross,stop='event_budget' if dropped or len(neighbors)>budget else 'stable_partition')
        winner['accepted'] = True
        state = best
        coeff = best.dictionary.coefficients
        padded = np.pad(coeff,((0,0),(1,1),(0,0)))
        for part,wave in zip(state.partition,(padded[:,:-2]+4*coeff+padded[:,2:])/6):
            for k in part:
                waves[k] = wave
    return state,dict(trace=trace,cross=cross,stop='iteration_budget')
