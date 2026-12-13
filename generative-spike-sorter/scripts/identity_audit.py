"""Frozen transductive identity checks. Finish inference before importing evaluation."""
from dataclasses import replace
from hashlib import sha256
import json
import sys
import torch

from collision_audit import fixture, measured, trains, hard
from real_qualification import dandi, gin, hybrid, metrics
from gensort.inference.explicit import fit
from gensort.inference.wideband import sort_ring


SEEDS = (505151,544303,583337,622417,661513)


def cases():
    yield '79631:collision',measured(fixture(79631,'collision')[0]),False
    for seed in SEEDS:
        for kind in ('collision','burst','noise','identical','attenuated'):
            yield f'{seed}:{kind}',measured(fixture(seed,kind)[0]),False
    for key,b,_,_ in injections():
        yield key,b,True


def injections():
    sources = list(gin())
    montague = dandi()
    for i,seed in enumerate((30293,*SEEDS[:3])):
        yield f'gin:{i}',*hybrid(sources[i-1],seed)
    for i,seed in enumerate((83911,*SEEDS[:3])):
        # Clip 0 reproduces the old tail; the others occupy disjoint 6 s windows.
        end = len(montague.raw) if not i else int(6*(i+1)*montague.clock.rate_hz)
        source = replace(montague,raw=montague.raw[:end],valid=montague.valid[:end])
        yield f'dandi:{i}',*hybrid(source,seed)


def predict():
    out = {}
    for name,b,wide in cases():
        fitted = sort_ring(b) if wide else fit(b)
        r = fitted.discoveries[0] if wide else fitted.discovery
        result = fitted.refinement
        predictions = trains(result.events)
        out[name] = dict(voltage=sha256(b.raw).hexdigest(),rate=b.clock.rate_hz,origin_s=b.clock.origin_s,
                         initial=len(r.units),active=len(predictions),proposals=len(fitted.seeds),rejected=len(result.rejected),
                         truncated=sum(x.get('truncated',False) for x in result.trace),
                         decisions=[x for x in r.diagnostics if 'kind' in x],
                         trains_sha256=sha256(json.dumps(predictions,sort_keys=True).encode()).hexdigest(),
                         predictions=predictions)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    return out


def score(rows):
    for key,row in rows.items():
        dataset,case = key.split(':')
        if dataset in ('gin','dandi'):
            continue
        pred = row.pop('predictions')
        y,ref = fixture(int(dataset),case)
        assert sha256(y).hexdigest()==row['voltage']
        row['scores'] = hard(ref,pred,4.)
    for key,b,ref,tags in injections():
        row = rows[key]
        assert sha256(b.raw).hexdigest()==row['voltage']
        full = metrics(ref,row.pop('predictions'),row['rate'],tags)
        row['scores'] = {k:full[k] for k in ('mapping','missed','unmatched','tp','fn','mapped_events',
                       'mapped_precision','recall','mapped_f1','median_us','by_type_recall')}
    return rows


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(score(predict()),allow_nan=False))
