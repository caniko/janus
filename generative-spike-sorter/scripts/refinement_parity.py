"""Same seeds, objective, beam and optimizer budget; only cubic evaluation changes."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch

from gensort.inference.refine import refine, _components
from gensort.inference.wideband import sort_ring
from real_qualification import dandi, gin, hybrid


def compare(block):
    fit = sort_ring(block)
    groups = list(_components(fit.seeds,len(fit.coefficients[0])//2+3))
    # Span the recording; never cut a component in half.
    selected = np.linspace(0,len(groups)-1,min(32,len(groups)),dtype=int)
    seeds = [e for i in selected for e in groups[i]]
    def apply(backend):
        start = perf_counter()
        result = refine(block,fit.noise,fit.units,fit.coefficients,seeds,
                        hypotheses=4,iterations=16,backend=backend)
        return result,perf_counter()-start
    timings = {'autograd':[],'quadratic':[]}
    for backend in timings:
        apply(backend)
    outputs = {}
    for order in (tuple(timings),tuple(reversed(timings)),tuple(timings)):
        for backend in order:
            outputs[backend],elapsed = apply(backend)
            timings[backend].append(elapsed)
    a,b = outputs.values()
    def positions(r):
        return {e.event_id:(e.sample_index+e.fractional_offset,e.amplitude_rel) for e in r.events}
    left,right = positions(a),positions(b)
    keys = sorted(left.keys()&right.keys())
    delta = np.array([np.subtract(left[k],right[k]) for k in keys])
    diffs = [abs(x['score']-y['score']) for t,u in zip(a.trace,b.trace,strict=True)
             for x,y in zip(t['alternatives'],u['alternatives'],strict=True)]
    return dict(voltage=sha256(block.raw).hexdigest(),components=len(selected),proposals=len(seeds),
                accepted=[len(left),len(right)],changed_ids=sorted(left.keys()^right.keys()),
                max_time_samples=float(abs(delta[:,0]).max()),max_relative_amplitude=float(abs(delta[:,1]).max()),
                max_alternative_nll_difference=max(diffs),wall_s=timings,
                median_speedup=float(np.median(timings['autograd'])/np.median(timings['quadratic'])))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(dict(gin=compare(hybrid(list(gin())[-1],30293)[0]),
                          montague=compare(hybrid(dandi(),83911)[0])),allow_nan=False))
