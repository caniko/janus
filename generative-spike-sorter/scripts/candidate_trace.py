"""Localize the archived m57 failure. Run scoring separately, never inside fitting."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from collision_audit import trains
from gensort.contracts import Block,Clock
from gensort.inference.wideband import spike_band,sort_ring
from paired_followup import COUNTS,FS,FRAMES,checked_nwb


def source(counts, name, rate, gain, offset):
    n,d = counts.shape
    return Block(Clock(name,'adc',n,0.,rate),0,tuple(map(str,range(d))),tuple(str(i//4) for i in range(d)),
                 counts,np.ones((n,d),bool),(gain,)*d,(offset,)*d)


def cascade(block,fit):
    seeds = fit.seeds
    records = fit.refinement.trace
    def ids(test):
        selected = {i for t in records if test(t) for i in t['ids']}
        return trains(e for e in seeds if e.event_id in selected)
    def singleton(t):
        return any(len(a['ids'])==1 for a in t.get('alternatives',()))
    raw = {}
    for i,r in enumerate(fit.discoveries):
        raw[str(i)] = sorted({c.get('trigger_index',c['sample_index']) for c in r.candidates})
    stages = dict(trigger=raw,cluster=trains(e for r in fit.discoveries for e in r.events),
                  matched=trains(seeds),truncated=ids(lambda t:t.get('truncated')),
                  null_component=ids(lambda t:t.get('selected')==[]),
                  no_singleton=ids(lambda t:not singleton(t)),rejected=trains(fit.refinement.rejected),
                  final=trains(fit.refinement.events))
    return dict(voltage=sha256(block.raw).hexdigest(),rate=block.clock.rate_hz,
                start=block.start,stop=block.stop,stages=stages,
                component_sizes=dict(Counter(len(t['ids']) for t in records)),
                null_winners=sum(t.get('selected')==[] for t in records),
                truncated=sum(bool(t.get('truncated')) for t in records),
                median_spike_band_correlation=float(np.median(np.corrcoef(block.raw.T)[np.triu_indices(len(block.channel_ids),1)])),
                groups=[dict(units=len(r.units),status=r.status) for r in fit.discoveries])


def baseline():
    counts = np.load(COUNTS,mmap_mode='r',allow_pickle=False)
    protocol = json.loads(Path('verification/m57_protocol.json').read_text())
    if counts.shape!=(FRAMES,32) or sha256(counts).hexdigest()!=protocol['acquisition']['raw_sha256']:
        raise ValueError('raw input differs from archived recording')
    b = spike_band(source(counts,'m57',FS,1e6,0.))
    report = cascade(b,sort_ring(b))
    locked = json.loads(Path('runs/m57-pred-1.json').read_text())['results']
    if report['voltage']!=locked['voltage_sha256'] or report['stages']['final']!=locked['explicit']:
        raise ValueError('failed to reproduce sealed prediction')
    assert 'gensort.evaluation' not in sys.modules
    return report


def coverage_count(reference, predicted, tolerance):
    """Maximum cardinality only. Match earliest feasible pair in sorted streams.

    Crossing matches can be uncrossed within the same tolerance. This avoids
    a square Hungarian allocation across every trigger on the probe.
    """
    j = matched = 0
    for t in reference:
        while j<len(predicted) and predicted[j]<t-tolerance:
            j += 1
        if j<len(predicted) and predicted[j]<=t+tolerance:
            matched += 1
            j += 1
    return matched


def evaluate(report):
    with checked_nwb() as f:
        t = f['units/spike_times'][:]*report['rate']
    t = np.sort(t[(t>=report['start'])&(t<report['stop'])])
    result = {}
    for stage,series in report.pop('stages').items():
        combined = np.array(sorted(x for events in series.values() for x in events))
        def count(values):
            return coverage_count(t,values,.0002*report['rate'])
        result[stage] = dict(events=len(combined),any_train_matches=count(combined),
                             best_single_train_matches=max((count(x) for x in series.values()),default=0))
    return dict(report,reference=len(t),coverage=result,
                note='Any-train coverage ignores identity; counts include chance matches. Truncated, null, no-singleton and rejected sets overlap. These are not disjoint losses or causal attributions.')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==['predict']:
        result = baseline()
    elif sys.argv[1:2]==['score']:
        result = evaluate(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise SystemExit('predict | score TRACE')
    print(json.dumps(result,allow_nan=False))
