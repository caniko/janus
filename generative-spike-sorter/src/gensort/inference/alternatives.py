"""Conditional assignment profiles at fixed times. No probability conversion."""
from dataclasses import asdict,replace
from itertools import product
import numpy as np
from scipy.optimize import lsq_linear
import torch
from ..model import render
from ..objective import HISTORY


def profiles(block,noise,bank,candidates,*,noise_status,budget=64,penalty=12.):
    """Score one isolated component. Other contributions must already be subtracted."""
    if (block.start or block.stop!=block.clock.length or not candidates or not bank or budget<2
            or block.operator_id!='measured_uv' or not np.isfinite(penalty) or penalty<0
            or noise_status not in ('noise_model_inadequate','adequate_development_only','insufficient_support')
            or len({e.event_id for e in candidates})!=len(candidates)):
        raise ValueError('invalid component, noise declaration or budget')
    obj = noise.condition(block.valid)
    def white(v):
        return torch.cat([x.flatten() for x in obj.whiten(v)]).numpy()
    target = white(torch.from_numpy(block.voltage()))
    ids = sorted(bank)
    atoms = {}
    for i,e in enumerate(candidates):
        e.validate(block.clock,bank[e.key][0])
        for key in ids:
            u,c = bank[key]
            h = len(c)//2+2+HISTORY
            if (u.key!=key or u.support_channel_ids!=block.channel_ids or e.sample_index<h
                    or e.sample_index+h>=block.stop or not block.valid[e.sample_index-h:e.sample_index+h+1].all()):
                raise ValueError('mismatched support or incomplete conditioning halo')
            z = torch.tensor([e.fractional_offset,1.,u.baseline_amplitude_uv],dtype=torch.float64)
            atoms[i,key] = white(render(block.clock,torch.tensor([e.sample_index]),z[:1],z[1:2],z[2:],torch.from_numpy(c[None])))
    rows = []
    n = len(candidates)
    def choices():
        yield (None,)*n
        yield tuple(e.key for e in candidates)
        for i in range(n):
            for k in ids:
                yield (None,)*i+(k,)+(None,)*(n-i-1)
        yield from product([None]+ids,repeat=n)
    seen = set()
    for choice in choices():
        if choice in seen:
            continue
        seen.add(choice)
        active = [(i,k) for i,k in enumerate(choice) if k is not None]
        events = []
        residual = target
        if active:
            x = np.column_stack([atoms[p] for p in active])
            fit = lsq_linear(x,target,bounds=(.25,4.),method='bvls',max_iter=64)
            if not fit.success:
                raise ValueError('conditional amplitude budget exhausted')
            residual = fit.fun
            for (i,key),amp in zip(active,fit.x):
                events.append(asdict(replace(candidates[i],unit_id=key[0],template_version=key[1],amplitude_rel=float(amp))))
        score = float(.5*residual @ residual+obj.normalization+penalty*len(events))
        rows.append(dict(kind=('no_event' if not events else 'single' if len(events)==1 else 'overlap'),events=events,score=score))
        if len(rows)>=budget:
            break
    rows.sort(key=lambda r:r['score'])
    for r in rows:
        r['delta_nll_penalized'] = r['score']-rows[0]['score']
    truncated = len(rows)<(1+len(ids))**n
    return dict(score_type='uncalibrated_profile_objective',confidence_kind='objective_delta',noise_status=noise_status,
                conditioning='Fixed candidate centers, dictionary, AR innovations, background and other components. Amplitudes refitted.',
                penalty_nats=penalty,scored=obj.scored,active_set_truncated=truncated,alternatives=rows,
                abstentions=[dict(kind='unassigned_unit',event_id=e.event_id,amplitude_rel=None,score=None) for e in candidates]
                +[dict(kind='other_hypothesis',score=None,reason='outside proposed times or search budget')])
