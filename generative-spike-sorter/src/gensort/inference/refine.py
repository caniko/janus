"""Local fixed-bank refinement. Candidate IDs and unit versions survive recentering."""
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
import torch

from ..contracts import Clock, canonical
from ..model import render
from ..objective import HISTORY
from .quadratic import compile_component, _whitened_knots
from .transient import resolve_aliases


@dataclass(frozen=True)
class Refinement:
    events: tuple
    rejected: tuple
    trace: tuple
    score_type: str = 'uncalibrated_penalized_conditional_nll'


def _position(e):
    return e.sample_index + e.fractional_offset


def _components(events, radius):
    # Include the search radius and temporal tails across ALL physical contacts.
    component = []
    for e in sorted(events,key=lambda e: (_position(e), e.key, e.event_id)):
        if component and _position(e)-_position(component[-1]) > 2*radius+HISTORY:
            yield component
            component = []
        component.append(e)
    if component:
        yield component


def _sparse(group, bank, cache, noise, target, start, penalty, pairs):
    """Rank by bounded single-event gain, then take one residual pursuit pass.

    Integer centers only for proposals. Use local slices, not a dense Gram
    matrix on long chains. All proposals still face the full continuous fit.
    """
    residual = target.numpy().copy()
    ranked = []
    for i,e in enumerate(group):
        unit,c = bank[e.key]
        if e.key not in cache:
            cache[e.key] = _whitened_knots(noise,unit,c)
        p = np.pad(cache[e.key],((2,2),(0,0)))
        kernel = (p[:-2]+4*p[1:-1]+p[2:])/6
        begin = e.sample_index-start-HISTORY-len(c)//2-1
        window = residual[begin:begin+len(kernel)]
        energy = float(np.sum(kernel*kernel))
        if not energy:
            continue
        dot = float(np.sum(window*kernel))
        amp = min(4.,max(.25,dot/energy))
        ranked.append((amp*(.5*amp*energy-dot),i,energy,kernel,window))
    if not ranked:
        return
    ranked.sort(key=lambda row:row[:2])
    # Give separated peaks first access to the four continuous singleton
    # slots, then competing units at the same peak. All remaining primaries
    # still receive a bounded marginal trial in the residual pass below.
    singles = []
    separation = len(bank[group[0].key][1])//6
    for separated in (True, False):
        for loss, i, *_ in ranked:
            if singles and (-loss <= penalty or len(singles) == 4):
                break
            if separated:
                if any(abs(_position(group[i])-_position(group[j])) <= separation for j in singles):
                    continue
            elif any(group[i].key == group[j].key for j in singles):
                continue
            singles.append(i)
            yield (i,),False
    chosen = []
    for _,i,energy,kernel,window in ranked:
        dot = float(np.sum(window*kernel))
        amp = min(4.,max(.25,dot/energy))
        if amp*(dot-.5*amp*energy)>penalty:
            window -= amp*kernel
            chosen.append(i)
    if chosen:
        subset = tuple(sorted(chosen))
        yield subset,False
        if pairs:
            proposal = _collision_subset(group,subset,pairs)
            if proposal:
                yield proposal,True


def _collision_subset(group, chosen, pairs, partners=None):
    """One bounded substitution; retain pursuit picks outside the collision."""
    for i in chosen:
        pair = pairs.get(group[i].key)
        if pair is None:
            continue
        center = group[i].sample_index
        replacement = []
        for key,lag in pair:
            if partners is not None and lag==0:
                partner = partners.get(group[i].event_id)
                if partner is None:
                    break
                replacement.append(partner)
                continue
            match = [(abs(e.sample_index-center-lag),j) for j,e in enumerate(group)
                     if e.key==key and abs(e.sample_index-center-lag)<=1]
            if not match:
                break
            replacement.append(min(match)[1])
        if len(replacement)==2:
            lo,hi = sorted(center+lag for _,lag in pair)
            keep = [j for j in chosen if not lo-1<=group[j].sample_index<=hi+1]
            return tuple(sorted(keep+replacement))


def _hypotheses(n, budget):
    yield ()
    yield tuple(range(n))
    left = budget-2
    for size in range(n-1,0,-1):
        for subset in combinations(range(n),size):
            if not left:
                return
            yield subset
            left -= 1


def refine(block, noise, units, coefficients, candidates, *, penalty=12., hypotheses=16, iterations=32,
           backend='autograd', sparse=False, shared_transient=False, pairs=None, reserved=None,
           _frozen=None):
    """One fixed, centered measured-voltage block; at most +/-1 sample from each seed.

    Compare current, null, joint and bounded leave-out sets. A complete prefix
    and tail are required; incomplete components are retained but not optimized.
    The quadratic backend uses the identical cubic and likelihood on complete
    components. The autograd oracle handles workspaces above the compile cap.
    Sparse pursuit may add four singletons, a greedy subset and one replacement.
    Reserved IDs may only replace their own winning compound in a joint
    pair. They never enter pursuit, the base beam or incomplete-support calls.
    Shared-transient competition requires noise fitted on full contrasts.
    Its null fits the same free common voltage as every spike hypothesis.
    Internal waveform comparisons replay an existing trace instead of
    nominating new subsets from the changed templates.
    """
    if (block.clock.rate_hz is None or block.operator_id!='measured_uv' or not np.isfinite(penalty)
            or backend not in ('autograd','quadratic') or penalty < 0 or hypotheses < 2 or iterations < 1
            or len(units)!=len(coefficients)
            or len({e.event_id for e in candidates}) != len(candidates)):
        raise ValueError('invalid refinement configuration')
    if shared_transient and (len(noise.coordinates) != len(block.channel_ids)-1
                             or not np.allclose(noise.coordinates.sum(axis=1), 0., atol=1e-12)):
        raise ValueError('fit shared-transient noise in contrast coordinates')
    if not candidates:
        return Refinement((),(),())
    if reserved:
        by_id = {e.event_id:e for e in candidates}
        for partner,anchor in reserved.items():
            a,b = by_id.get(anchor),by_id.get(partner)
            pair = pairs.get(a.key) if a and pairs else None
            if (not b or anchor in reserved or not pair or len(pair)!=2
                    or pair[0][1]==0 or pair[1]!=(b.key,0) or _position(a)!=_position(b)):
                raise ValueError('reserved partner requires a delayed source and a centered source')
    bank = {u.key:(u,c) for u,c in zip(units,coefficients)}
    if len(bank)!=len(units) or len({c.shape for c in coefficients})!=1:
        raise ValueError('one common grid and unique unit versions required')
    for e in candidates:
        unit, c = bank[e.key]
        e.validate(block.clock,unit)
        if unit.support_channel_ids != block.channel_ids or c.shape[1]!=len(block.channel_ids) or not .25<=e.amplitude_rel<=4:
            raise ValueError('check channel order and relative amplitude bounds')
    radius = coefficients[0].shape[0]//2 + 3
    y = torch.from_numpy(block.voltage())
    kept, rejected, trace = [], [], []
    cache = {}
    for group in _components(candidates,radius):
        start = group[0].sample_index-radius-HISTORY
        stop = group[-1].sample_index+radius+1+HISTORY
        frozen = None if _frozen is None else _frozen[group[0].event_id]
        if frozen is not None:
            ordered = {e.event_id:e for e in group}
            group = [ordered[i] for i in frozen['ids']]
            primary = group[:len(group)-len(frozen.get('reserved',()))]
        elif reserved and any(e.event_id in reserved for e in group):
            primary = [e for e in group if e.event_id not in reserved]
            group = primary+[e for e in group if e.event_id in reserved]
        else:
            primary = group
        ids = [e.event_id for e in group]
        row = dict(ids=ids)
        if len(primary)<len(group):
            row['reserved'] = frozen['reserved'] if frozen is not None else {
                i:reserved[i] for i in ids[len(primary):]}
        sl = slice(start-block.start,stop-block.start)
        if start<block.start or stop>block.stop or not block.valid[sl].all():
            row['status'] = 'incomplete_support'
            trace.append(row)
            kept.extend(primary)
            if group is not primary:
                rejected.extend(group[len(primary):])
            continue
        clock = Clock(block.clock.segment_id,block.clock.clock_id,stop-start,block.clock.seconds(start),block.clock.rate_hz)
        objective = noise.condition(block.valid[sl])
        target = next(objective.whiten(y[sl]))
        compiled = None
        if backend=='quadratic':
            compiled = compile_component(group,bank,cache,noise,target,start,objective.normalization)
        if compiled is None:
            baseline = torch.tensor([bank[e.key][0].baseline_amplitude_uv for e in group],dtype=torch.float64)
            shapes = torch.from_numpy(np.stack([bank[e.key][1] for e in group]))
        seed = np.array([[_position(e)-start,e.amplitude_rel] for e in group],dtype=np.float64)
        alternatives = []
        replacement = local = None
        if frozen is not None:
            index = {i:j for j,i in enumerate(ids)}
            subsets = []
            for trial in frozen['alternatives']:
                subset = tuple(index[i] for i in trial['ids'])
                subsets.append(subset)
                if trial.get('proposal')=='local_pair':
                    local = subset
                elif trial.get('proposal')=='collision_pair':
                    replacement = subset
        else:
            subsets = list(_hypotheses(len(primary), hypotheses))
        if frozen is None and sparse and len(subsets)<2**len(primary):
            for subset,paired in _sparse(primary,bank,cache,noise,target,start,penalty,pairs):
                if subset not in subsets:
                    subsets.append(subset)
                    if paired:
                        replacement = subset
        # Defer the local alternative until the ordinary search has chosen
        # a winner. Retain its neighbors outside the contested span.
        if frozen is None and len(primary)<len(group):
            subsets.append(None)
        winner = None
        for subset in subsets:
            if subset is None:
                selected = {e.event_id for e in best}
                chosen = [i for i,e in enumerate(primary) if e.event_id in selected]
                partners = {reserved[ids[i]]:i for i in range(len(primary),len(group))}
                local = _collision_subset(primary,chosen,pairs,partners)
                if not local:
                    break
                subset = local
            if not subset:
                best_loss = float(.5*target.square().sum()+objective.normalization)
                best = []
                alternatives.append(dict(ids=[],score=best_loss,status='null'))
                continue
            indices = list(subset)
            x0 = seed[indices].ravel()
            bounds = [(t-1,t+1) if i%2==0 else (.25,4.) for i,t in enumerate(x0)]

            if compiled is not None:
                evaluate = compiled(indices,penalty)
            else:
                base, shape = baseline[indices], shapes[indices]

                def evaluate(x):
                    z = torch.tensor(x,requires_grad=True)
                    t, amp = z[::2], z[1::2]
                    centers = torch.floor(t+.5).long()
                    prediction = render(clock,centers,t-centers,amp,base,shape)
                    diff = target-next(objective.whiten(prediction))
                    loss = .5*diff.square().sum()+objective.normalization+penalty*len(indices)
                    return loss.item(), torch.autograd.grad(loss,z)[0].numpy()

            initial = evaluate(x0)[0]
            if subset==subsets[1]:
                before = initial
                if initial < best_loss:
                    best_loss, best = initial, primary
            seed_loss, x = initial, x0
            for shift in (-.5,.5):
                trial = x0.copy()
                trial[::2] += shift
                value = evaluate(trial)[0]
                if value < seed_loss:
                    seed_loss, x = value, trial
            result = minimize(evaluate,x,method='L-BFGS-B',jac=True,bounds=bounds,
                              options={'maxiter':iterations,'maxls':12,'ftol':1e-12})
            status = 'converged' if result.success else 'budget_or_failed_search'
            if np.isfinite(result.fun) and result.fun < seed_loss:
                x, seed_loss = result.x, float(result.fun)
            else:
                status = 'rollback_to_seed'
            alternatives.append(dict(ids=[ids[i] for i in indices],score=seed_loss,status=status))
            if subset==replacement or subset==local:
                proposal = 'local_pair' if subset==local else 'collision_pair'
                alternatives[-1].update(proposal=proposal,won=False)
            if seed_loss < best_loss-1e-9:
                winner = alternatives[-1]
                best_loss, best = seed_loss, []
                for i,(t,amp) in zip(indices,x.reshape(-1,2)):
                    index, offset = canonical(float(t))
                    index += start
                    best.append(replace(group[i],sample_index=index,fractional_offset=offset,
                                        time_seconds=block.clock.seconds(index,offset), amplitude_rel=float(amp)))
        if winner and 'proposal' in winner:
            winner['won'] = True
        row.update(before=before, after=best_loss, selected=sorted(e.event_id for e in best),
                   truncated=len(alternatives)<2**len(group), alternatives=alternatives)
        if shared_transient:
            # An unused reserve is not an independent synchrony hypothesis.
            eligible = primary
            if group is not primary:
                eligible = primary+[e for e in group[len(primary):] if e.event_id in row['selected']]
            best = resolve_aliases(eligible, bank, best, row)
        trace.append(row)
        selected = set(row['selected'])
        kept.extend(best)
        rejected.extend(e for e in group if e.event_id not in selected)
    return Refinement(tuple(sorted(kept,key=lambda e: (_position(e),e.event_id))),tuple(rejected),tuple(trace))
