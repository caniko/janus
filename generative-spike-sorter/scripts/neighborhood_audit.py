"""Development only. Never read a biological reference or import scoring during fitting."""
from dataclasses import asdict,replace
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from candidate_trace import source
from collision_audit import trains,hard
from development_audit import noise_audit
from gensort.inference.wideband import spike_band,sort_ring
from profile_solver import acquire
from real_qualification import metrics


PROFILES = {
    'classic': {},
    'sparse': dict(sparse=True),
    'innovation': dict(sparse=True,innovation=True),
    'contrast': dict(sparse=True,innovation=True,neighborhood='contrast'),
    'overlap': dict(sparse=True,innovation=True,neighborhood='overlap'),
}


def inject(block,seed,case):
    """Independent analytic pulses in raw samples, including one cross-group footprint."""
    rng = np.random.default_rng(seed)
    y = block.voltage()
    fs = block.clock.rate_hz
    band = spike_band(block)
    scale = np.median(abs(band.raw-np.median(band.raw,axis=1,keepdims=True)))/.67448975
    ref = {'a':[],'b':[]}
    tags = []
    for i,origin in enumerate(np.arange(.08,len(y)/fs-.08,.032)):
        kind = ('isolated','burst','collision')[i%3]
        if case=='identical':
            kind = 'isolated'
        for k,key in enumerate(ref):
            shape_id = 0 if case=='identical' else k
            at = origin + k*(.00013 if kind=='collision' else .012)
            peak = (3,len(block.channel_ids)-3)[shape_id]
            footprint = np.zeros(y.shape[1])
            footprint[peak-1:peak+2] = [-.34,-1.,-.73] if not shape_id else [.57,-1.,-.37]
            pulses = [(at,1.)]
            if kind=='burst':
                pulses.append((at+.003,.55))
            for center,amp in pulses:
                q = center*fs+rng.uniform(-.45,.45)
                j = round(q)
                x = (np.arange(j-45,j+46)-q)/fs*1000
                shape = 1/(1+(x/(.085+.018*shape_id))**2)-.35*np.exp(-.5*((x-.27)/.125)**2)
                y[j-45:j+46] += (19*scale*amp)*shape[:,None]*footprint
                ref[key].append(q*band.clock.rate_hz/fs)
                if not k:
                    tags.append(kind)
    return spike_band(replace(block,raw=y,gain_uv=(1.,)*y.shape[1],offset_uv=(0.,)*y.shape[1])),ref,tags


def fixture(key,seed):
    if key in ('dense','dandi'):
        b = acquire(key)[0]
        n = int(3*b.clock.rate_hz)
        return inject(replace(b,start=b.stop-n,raw=b.raw[-n:],valid=b.valid[-n:]),584611+seed,key)
    rng = np.random.default_rng(591031+seed)
    y = rng.normal(size=(90000,12))
    if key!='white':
        y += 3*rng.normal(size=(len(y),1))
    if key=='transient':
        y[1000::900] -= 80.
    raw = source(y,'development',30000.,1.,0.)
    if key in ('white','common','transient'):
        return spike_band(raw),{},[]
    if key not in ('identical','boundary'):
        raise ValueError(key)
    return inject(raw,599021+seed,key)


def describe(fit):
    trace = fit.refinement.trace
    events = fit.refinement.events
    raw = json.dumps([asdict(e) for e in events],sort_keys=True,allow_nan=False).encode()
    return dict(bank=len(fit.units),extended=sum(u.template_version=='cross-support-1' for u in fit.units),
                aliases=sum(d.get('kind')=='shared_proposal_origin' for r in fit.discoveries for d in r.diagnostics),
                triggers=sum(len(r.candidates) for r in fit.discoveries),clustered=sum(len(r.events) for r in fit.discoveries),
                candidates=len(fit.seeds),rejected=len(fit.refinement.rejected),events=len(events),trains=len(trains(events)),
                truncated=sum(bool(t.get('truncated')) for t in trace),
                extra_winners=sum(t['after']<min(a['score'] for a in t['alternatives'][:4])-1e-8 for t in trace if len(t.get('alternatives',()))>4),
                event_sha256=sha256(raw).hexdigest(),predictions=trains(events),seeds=trains(fit.seeds))


def evaluate(key,seed):
    block,_,_ = fixture(key,seed)
    digest = sha256(block.raw).hexdigest()
    rows = {}
    for name,options in PROFILES.items():
        rows[name] = describe(sort_ring(block,**options))
        assert digest==sha256(block.raw).hexdigest()
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    replay,ref,tags = fixture(key,seed)
    assert digest==sha256(replay.raw).hexdigest()
    fs = block.clock.rate_hz
    for row in rows.values():
        pred,seeds = row.pop('predictions'),row.pop('seeds')
        if not ref:
            continue
        for stage,values in [('proposal',seeds),('refined',pred)]:
            scores = metrics(ref,values,fs,tags)
            row[stage] = {k:scores[k] for k in ('tp','fn','mapped_precision','recall','mapped_f1','by_type_recall','median_us')}
            if key not in ('dense','dandi'):
                row[stage]['exhaustive_f1'] = scores['micro_f1']
            if key=='identical':
                pooled = {'single':sorted(ref['a']+ref['b'])}
                row[stage]['pooled_single_f1'] = hard(pooled,values,.0002*fs)['micro_f1']
    return dict(voltage_sha256=digest,segment=block.clock.segment_id,rate=fs,seed_offset=seed,
                reference=sum(map(len,ref.values())),profiles=rows)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    key = sys.argv[1]
    if key=='noise':
        result = {k:noise_audit(acquire(k)[-1],rotated=True) for k in ('gin','dandi','dense')}
    else:
        result = evaluate(key,int(sys.argv[2]) if len(sys.argv)>2 else 0)
    print(json.dumps(result,allow_nan=False))
