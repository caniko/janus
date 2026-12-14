"""Opened-only trial. Predict with no labels; score the complete frozen set separately."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

import bio_diagnosis
import paired_recall
from benchmark_cpu import scores
from collision_audit import trains
from gensort.inference.followers import extend
from gensort.inference.wideband import production
from paired_v3 import SEALS, committed, verify


PLAN = json.loads(committed(Path('verification/follower_trial_protocol.json')))
V3 = json.loads(committed(Path('verification/production_precision_v3.json')))


def digest(pred):
    return sha256(json.dumps(pred, sort_keys=True, allow_nan=False).encode()).hexdigest()


def shifts(rate):
    offsets = np.arange(round(.025*rate), round(.250*rate)+1)
    return np.r_[0, np.random.default_rng(413093).choice(np.r_[-offsets, offsets], 199, replace=False)]


def summary(values):
    null = np.asarray(values[1:])
    return dict(observed=int(values[0]), mean=float(null.mean()),
                p99=int(np.quantile(null, .99, method='higher')),
                rank_p=(1+int((null >= values[0]).sum()))/len(values))


def forecast(block):
    before = sha256(block.raw).hexdigest()
    fit = production(block)
    updated, report = extend(block, fit, shifts=shifts(block.clock.rate_hz))
    if before != sha256(block.raw).hexdigest() or 'gensort.evaluation' in sys.modules:
        raise ValueError('input mutation or evaluator loaded while fitting')
    prior = {e.event_id: e for e in fit.refinement.events}
    events = updated.refinement.events
    if {e.event_id: e for e in events if e.event_id in prior} != prior:
        raise ValueError('existing fit changed')
    bank = {u.key: u for u in updated.units}
    for e in events:
        e.validate(block.clock, bank[e.key])
    report['peaks'] = summary(report['peaks'])
    return dict(voltage=before, report=report, baseline=trains(fit.refinement.events),
                candidate=trains(events), additions=trains(e for e in events if e.event_id not in prior))


def opened(root):
    frozen = json.loads(committed(SEALS))
    manifest, rows = verify(root, frozen['candidate'])
    if manifest != frozen:
        raise ValueError('changed v3 replay matrix')
    return {key: arms['production'] for key, arms in rows.items()}


def voltage(root, key, arms):
    if key not in PLAN['opened']:
        raise ValueError('not an opened recording')
    if key in arms:
        return paired_recall.voltage(root, key, arms[key])
    return bio_diagnosis.voltage(key)


def baseline(key, arms):
    if key in arms:
        return digest(arms[key]['trains'])
    return V3['opened'][key]['prediction_sha256']


def predict(root, key):
    arms = opened(root)
    row = forecast(voltage(root, key, arms))
    if digest(row['baseline']) != baseline(key, arms):
        raise ValueError('production differs from archived trains')
    return row


def _timing(ref, extra, rate):
    """Signed errors for new calls only. The wider window never affects the score."""
    calls = np.array([t for ts in extra.values() for t in ts])
    ticks = np.r_[-np.inf, ref, np.inf]
    i = np.searchsorted(ticks, calls)
    left, right = calls-ticks[i-1], calls-ticks[i]
    delta = np.where(left <= -right, left, right)
    near = delta[abs(delta) <= .0005*rate]
    return dict(within_200us=int((abs(near) <= .0002*rate).sum()),
                early_200_to_500us=int((near < -.0002*rate).sum()),
                late_200_to_500us=int((near > .0002*rate).sum()),
                beyond_500us=len(delta)-len(near),
                median_signed_us_within_500us=float(np.median(near)*1e6/rate) if len(near) else None)


def score(root, folder):
    arms = opened(root)
    rows = {k: json.loads((folder/f'{k}.json').read_bytes()) for k in PLAN['opened']}
    if any(digest(row['baseline']) != baseline(k, arms) for k, row in rows.items()):
        raise ValueError('wrong production replay')
    out = {}
    for key, row in rows.items():
        b = voltage(root, key, arms)
        if row['voltage'] != sha256(b.raw).hexdigest():
            raise ValueError('wrong analysis window')
        ref = paired_recall.reference(key, b)[0] if key in arms else bio_diagnosis.reference(key, b)
        base, candidate, extra = (row.pop(k) for k in ('baseline', 'candidate', 'additions'))
        if not extra.keys() <= base.keys() or {k: sorted(ts+extra.get(k, [])) for k, ts in base.items()} != candidate:
            raise ValueError('not an additive proposal')
        rate = b.clock.rate_hz
        old, new = (scores({'1': ref}, pred, rate) for pred in (base, candidate))
        times = b.start + (ref-b.start + shifts(rate)[:, None]) % len(b.raw)
        times[0] = ref
        near = paired_recall.pooled(times, extra) <= .0002*rate
        strict = paired_recall.pooled(ref, base) <= .0002*rate
        out[key] = dict(row, baseline_sha256=digest(base), candidate_sha256=digest(candidate),
                        reference=len(ref), baseline=old, candidate=new, additions_by_train={k:len(v) for k,v in extra.items()},
                        added_call_timing=_timing(ref, extra, rate),
                        new_coverage=int((near[0] & ~strict).sum()), shifted_matches=summary(near.sum(axis=1)))
    return out


def controls(group):
    from benchmark_ring import inject
    from identity_audit import cases
    from neighborhood_audit import fixture
    from real_qualification import dandi
    if group == 'ring':
        source = dandi()
        blocks = ((seed, inject(source, int(seed))[0]) for seed in V3['checks']['ring'])
    elif group == 'identity':
        blocks = ((key, b) for key, b, _ in cases())
    elif group == 'neighborhood':
        keys = (key.split(':') for key in V3['checks']['neighborhood'])
        blocks = ((f'{name}:{seed}', fixture(name, int(seed))[0]) for name, seed in keys)
    else:
        raise ValueError('unknown control group')
    result = {}
    for key, b in blocks:
        row = forecast(b)
        old, new = digest(row['baseline']), digest(row['candidate'])
        if group == 'ring' and old != V3['checks']['ring'][key]['results']['sha256']:
            raise ValueError('ring did not reproduce')
        result[key] = dict(voltage=row['voltage'], baseline_sha256=old, candidate_sha256=new,
                           events=sum(map(len, row['candidate'].values())), report=row['report'])
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1] == 'predict':
        result = predict(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == 'score':
        result = score(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == 'controls':
        result = controls(sys.argv[2])
    else:
        raise SystemExit('predict ROOT KEY | score ROOT FOLDER | controls GROUP')
    print(json.dumps(result, sort_keys=True, allow_nan=False))
