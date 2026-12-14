"""CPU benchmark CLI: voltage-only predictions, then SHA-256 gated paired scoring."""
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from candidate_trace import source
from collision_audit import trains
from frozen_comparison import comparator, OPTIONS
from gensort.inference.wideband import production, sort_ring, spike_band
from paired_followup import checked_nwb
from paired_ranges import FRAMES, opened
from real_qualification import metrics


LUPIN = dict(seed=113, job_kwargs=dict(n_jobs=1), n_peaks_per_channel=20000)


@contextmanager
def _lupin_rng(seed):
    # SI 0.106 omits seed in matched-filter noise chunks, peak selection
    # and analyzer sampling. This CLI runs one sorter at a time, n_jobs=1.
    # Leave explicit seeds (including existing Generators) untouched.
    original = np.random.default_rng
    stream = np.random.SeedSequence(seed)

    def seeded(seed=None):
        return original(stream.spawn(1)[0] if seed is None else seed)

    np.random.default_rng = seeded
    try:
        yield
    finally:
        np.random.default_rng = original


def lupin(block):
    import spikeinterface as si
    import spikeinterface.sorters as sorters
    np.random.seed(LUPIN['seed'])
    torch.manual_seed(LUPIN['seed'])
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        r = si.NumpyRecording(block.raw, block.clock.rate_hz)
        n = len(block.channel_ids)
        # Same all-contact neighborhood as MS5. Logical order, not anatomy.
        r.set_dummy_probe_from_locations(np.c_[np.arange(n), np.zeros(n)])
        raw = r.save(folder=Path(tmp)/'voltage', progress_bar=False)
        with _lupin_rng(LUPIN['seed']):
            sorting = sorters.run_sorter('lupin', raw, folder=Path(tmp)/'lupin', verbose=False, **LUPIN)
        return {str(k):(sorting.get_unit_spike_train(k)+block.start).tolist() for k in sorting.unit_ids}


def overlap(block, updated, audit):
    # Undoing a spatial partition is exact. A winning pair replacement
    # changes event times and membership; refit the old arm in that case.
    if audit['pair_wins']:
        return trains(sort_ring(block,innovation=True,sparse=True,neighborhood='overlap').refinement.events)
    parent = updated.copy()
    for row in audit['spatial_modes']:
        parent[row['parent']] = sorted(t for child in row['children'] for t in parent.pop(child))
    return parent


def explicit(block, shared=False):
    fit = production(block, shared_transient=shared)
    audit = [d for r in fit.discoveries for d in r.diagnostics if d.get('kind')=='spatial_modes']
    flags = [f for row in fit.refinement.trace for f in row.get('flags', ())]
    disputed = {e['event_id'] for f in flags for e in f['alternatives'][1]['contested']}
    events = fit.refinement.events
    counts = dict(candidates=len(fit.seeds), rejected=len(fit.refinement.rejected),
                  pair_wins=sum(a.get('won',False) for t in fit.refinement.trace for a in t.get('alternatives',())),
                  ambiguous_events=len(disputed), ambiguous_components=sum(bool(t.get('flags')) for t in fit.refinement.trace),
                  components=len(fit.refinement.trace), truncated=sum(t.get('truncated',False) for t in fit.refinement.trace),
                  abstention_rate=len(disputed)/(len(events)+len(disputed)) if events or disputed else None,
                  ambiguity_rate=sum(bool(t.get('flags')) for t in fit.refinement.trace)/len(fit.refinement.trace)
                  if fit.refinement.trace else None, shared_transient=shared, spatial_modes=audit)
    return trains(events), counts, flags


def predict(key, digest):
    raw = np.load(f'runs/{key}-acquisition.npy', mmap_mode='r', allow_pickle=False)
    if raw.shape!=(FRAMES,32) or sha256(raw).hexdigest()!=digest:
        raise ValueError('voltage digest or shape mismatch')
    if version('spikeinterface')!='0.106.0' or version('mountainsort5')!='0.5.10':
        raise ValueError('benchmark sorter version mismatch')
    b = spike_band(source(raw,key,30000.,1e6,0.))
    voltage = sha256(b.raw).hexdigest()
    updated, audit, _ = explicit(b)
    parent = overlap(b,updated,audit)
    other, nuisance, flags = explicit(b, True)
    predictions = dict(overlap=parent, production=updated, shared_transient=other,
                       mountainsort5=comparator(b), lupin=lupin(b))
    if voltage!=sha256(b.raw).hexdigest() or {'gensort.evaluation','gensort.synthetic','gensort.reference_scores'} & sys.modules.keys():
        raise RuntimeError('input mutation or evaluator import during prediction')
    return dict(key=key, source=digest, voltage=voltage, start=b.start, stop=b.stop, rate=b.clock.rate_hz,
                predictions=predictions, diagnostics=dict(production=audit,shared_transient=nuisance), flags=flags,
                options=dict(mountainsort5=OPTIONS,lupin=LUPIN),
                versions={p:version(p) for p in ('numpy','scipy','torch','numba','llvmlite','scikit-learn',
                                                 'isosplit5','mountainsort5','spikeinterface')})


def scores(ref, predictions, rate, tags=None):
    result = metrics(ref, predictions, rate, tags)
    fields = ['mapping','tp','fn','mapped_events','mapped_precision','recall','mapped_f1','median_us']
    if tags:
        fields.append('by_type_recall')
    return {k:result[k] for k in fields}


def score(key, first, second, seal, digest):
    raw = Path(first).read_bytes()
    if Path(first).samefile(second) or raw!=Path(second).read_bytes() or sha256(raw).hexdigest()!=seal:
        raise ValueError('prediction seal or replay mismatch')
    row = json.loads(raw)
    if (row['key']!=key or row['source']!=digest or row['rate']!=15000. or
            (row['start'],row['stop'])!=(150,449850) or row['options']!=dict(mountainsort5=OPTIONS,lupin=LUPIN)):
        raise ValueError('acquisition or method mismatch')
    with checked_nwb() if key=='m57' else opened(key,labels=True) as handle:
        f = handle if key=='m57' else handle[0]
        units = f['units']
        if len(units['id'])!=1:
            raise ValueError('expected one reference cell')
        times = units['spike_times'][:]*row['rate']
        if not np.isfinite(times).all() or np.any(np.diff(times)<0):
            raise ValueError('bad reference clock')
        t = times[(times>=row['start']) & (times<row['stop'])]
        ref = {str(units['id'][0]):t.tolist()}
        row['reference_bytes'] = None if key=='m57' else handle[1].fetched
    row.update(reference_events=len(t), seal=seal)
    row['scores'] = {name:scores(ref, pred, row['rate']) if len(t) else None
                     for name,pred in row.pop('predictions').items()}
    return row


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action,*args = sys.argv[1:]
    print(json.dumps({'predict':predict,'score':score}[action](*args), sort_keys=True, allow_nan=False))
