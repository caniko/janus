"""Synthetic geometry-specific coverage, including out-of-domain controls."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from dense_profile import fixture,scan,local_candidates


def assess(events,truth):
    # Within-unit pulses are separated by a full core, so no ambiguous matches.
    remaining = list(truth)
    errors = []
    for e in events:
        t = e['sample_index']+e['fractional_offset']
        for u,at in remaining:
            if u==e['unit_id'] and abs(at-t)<=1.:
                remaining.remove((u,at))
                errors.append(abs(at-t))
                break
    return dict(reference=len(truth),matches=len(errors),precision=len(errors)/len(events) if events else None,
                recall=len(errors)/len(truth),max_matched_error_samples=max(errors,default=None))


def evaluate(path,d,shanks,seed,stress):
    ids,groups,atoms,truth = fixture(path,4096,d,shanks,seed,staggered=shanks!=1,stress=stress)
    assert {a.unit.group_ids[0] for a in atoms}==set(groups.values())
    rows,times = [],[]
    for permuted in (False,True):
        order = np.random.default_rng(seed+1).permutation(d) if permuted else np.arange(d)
        candidates = 0
        def propose(block,atom):
            nonlocal candidates
            out = local_candidates(block,atom)
            candidates += len(out)
            return out
        events,row,time = scan(path,ids,groups,atoms,order,propose)
        identity = dict(seed=seed,shanks=shanks,stress=stress,permuted=permuted)
        rows.append(dict(**row,**identity,**assess(events,truth),candidates_including_halos=candidates))
        times.append(dict(**identity,**time))
        observed = sorted((e['unit_id'],e['sample_index']+e['fractional_offset'],e['amplitude_rel']) for e in events)
        if not permuted:
            reference = observed
        elif [r[0] for r in reference]==[r[0] for r in observed]:
            rows[-1]['permutation_max_abs_time_or_amplitude'] = max((abs(a[j]-b[j]) for a,b in zip(reference,observed)
                                                                    for j in (1,2)),default=0.)
        else:
            rows[-1]['identity_mismatch'] = True
    return rows,times


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,times = [],[]
    for d,shanks,seed in ((64,1,18377),(64,2,27143),(32,4,83401)):
        for stress in (False,True):
            with TemporaryDirectory() as root:
                r,t = evaluate(Path(root)/'signal',d,shanks,seed+int(stress),stress)
                rows.extend(r)
                times.extend(t)
    print(json.dumps(dict(runs=rows,unsupported=['unknown layout','moving probes','real dense probe accuracy',
                                              'automatic unit discovery','weak mismatched overlaps']),allow_nan=False))
    print(json.dumps(times),file=sys.stderr)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
