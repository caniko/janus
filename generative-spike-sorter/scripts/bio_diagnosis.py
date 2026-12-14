"""Forensics on already opened English cells. Fit first; never give labels to inference."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from benchmark_cpu import comparator, lupin, scores
from candidate_trace import cascade, source
from gensort.inference.transfer import integer_kernel
from gensort.inference.wideband import production, spike_band
from paired_followup import checked_nwb
from paired_ranges import opened


OPENED = ('m108', 'm57', 'm14', 'm113', 'm139')


def voltage(key):
    v2 = json.loads(Path('verification/sealed_paired_v2.json').read_text())
    record = (v2['development'] | v2['sealed'])[key]
    raw = np.load(f'runs/{key}-acquisition.npy', mmap_mode='r', allow_pickle=False)
    if sha256(raw).hexdigest() != record['source_sha256']:
        raise ValueError('wrong recording')
    b = spike_band(source(raw, key, 30000., 1e6, 0.))
    if sha256(b.raw).hexdigest() != record['voltage_sha256']:
        raise ValueError('analysis voltage mismatch')
    return b


def reference(key, b):
    with checked_nwb() if key == 'm57' else opened(key, labels=True) as src:
        f = src if key == 'm57' else src[0]
        ref = f['units/spike_times'][:] * b.clock.rate_hz
    return ref[(ref >= b.start) & (ref < b.stop)]


def snippets(b, t, radius=8):
    center = t[:, None] - b.start + np.arange(-radius, radius+1)
    j = np.floor(center).astype(int)
    if j.min() < 0 or j.max()+1 >= len(b.raw):
        raise ValueError('incomplete evaluation snippet')
    f = (center-j)[..., None]
    return (1-f)*b.raw[j] + f*b.raw[j+1]


def contrast(x):
    return x - np.median(x, axis=-1, keepdims=True)


def triggered(b, ref, scale):
    # Account for the peak search over all channels and lags in every null trial.
    x = snippets(b, ref)
    sta = x.mean(axis=0)/scale
    i, j = np.unravel_index(abs(sta).argmax(), sta.shape)
    null = []
    for shift in np.linspace(.1, 29.8, 199):
        ticks = b.start+10 + (ref-b.start-10+shift*b.clock.rate_hz) % (len(b.raw)-20)
        null.append(abs(snippets(b, ticks).mean(axis=0)/scale).max())
    halves = np.array_split(x, 2)
    return dict(peak_sd=float(abs(sta[i, j])), channel=int(j), lag_ticks=int(i)-8,
                split_signed_sd=[float(h[:, i, j].mean()/scale[j]) for h in halves],
                shift_peak_p95_sd=float(np.quantile(null, .95)),
                shift_rank_p=(1+int(np.sum(null >= abs(sta[i, j]))))/(1+len(null)),
                peak_channel_sta_sd=sta[:, j].round(3).tolist())


def near(series, t, tol=3.):
    return sorted(k for k, v in series.items() if np.any(abs(np.asarray(v)-t) <= tol))


def analyze(key, b, fit, others, ref):
    from gensort.evaluation import _match_times
    stages = cascade(b, fit)['stages']
    results = {name: scores({'1': ref}, pred, b.clock.rate_hz)
               for name, pred in dict(before=stages['final'], **others).items()}
    target = results['before']['mapping']['1']
    parent = target.split(':spatial:')[0]
    prod = np.asarray(stages['final'][target])
    lp = np.asarray(others['lupin'][results['lupin']['mapping']['1']])
    hits = dict(_match_times(ref, prod, 3.))
    lhits = dict(_match_times(ref, lp, 3.))
    good = np.isin(np.arange(len(prod)), list(hits.values()))
    events = [e for e in fit.refinement.events if e.unit_id == target]
    amp = np.array([e.amplitude_rel for e in events])
    scale = np.median(abs(b.raw), axis=0)/.67448975
    wave = contrast(snippets(b, prod))/scale
    peak = abs(wave[:, 5:12]).max(axis=(1, 2))
    shifted = b.start+10 + (prod-b.start-10+1500) % (len(b.raw)-20)
    floor = np.quantile(abs(contrast(snippets(b, shifted, 3))/scale).max(axis=(1, 2)), .95)
    unit, coeff = next((u, c) for u, c in zip(fit.units, fit.coefficients) if u.unit_id == parent)
    kernel = integer_kernel(unit, coeff)
    center = len(kernel)//2
    template = contrast(kernel[center-8:center+9])/scale
    residual = wave - amp[:, None, None]*template
    rms = np.sqrt(np.mean(residual**2, axis=(1, 2)))
    truth = contrast(snippets(b, ref)).mean(axis=0)/scale
    def similarity(x):
        return (x*truth).sum(axis=(-1, -2))/(np.linalg.norm(x, axis=(-1, -2))*np.linalg.norm(truth))
    # Comparison to the reference STA is descriptive, not a held-out classifier.
    cos = similarity(wave)
    lp_cos = similarity(contrast(snippets(b, lp))/scale)
    a = np.array([abs(prod-t).min() for t in lp])
    bank = {u.unit_id for u in fit.units}
    contests = {i: row for row in fit.refinement.trace for i in row['ids']}
    fp = []
    for i in np.flatnonzero(~good):
        t = prod[i]
        if np.any(abs(lp-t) <= 3):
            continue
        cluster = near(stages['cluster'], t)
        trigger = near(stages['trigger'], t)
        origin = 'parent' if parent in cluster else 'other_cluster' if cluster else 'trigger_only' if trigger else 'no_trigger'
        rival = [k for k in near(stages['matched'], t) if k != parent]
        row = contests[events[i].event_id]
        alternatives = [a['score'] for a in row['alternatives'] if events[i].event_id not in a['ids']]
        margin = round(min(alternatives)-row['after'], 3)
        fp.append([round(float(t), 4), origin, bool(rival), bool(peak[i] <= floor),
                   *[round(float(z[i]), 3) for z in (peak, amp, rms, cos)],
                   sorted(set(cluster)-bank), margin])
    missed = []
    for i, t in enumerate(ref):
        if i in hits:
            continue
        final = near(stages['final'], t)
        seed = near(stages['matched'], t)
        cluster = near(stages['cluster'], t)
        delta = prod[np.argmin(abs(prod-t))]-t
        if 3 < abs(delta) <= 7.5:
            reason = 'timing'
        elif any(k.split(':spatial:')[0] == parent for k in final):
            reason = 'sibling'
        elif parent in near(stages['rejected'], t):
            reason = 'refinement'
        elif final:
            reason = 'other_train'
        elif seed:
            reason = 'other_seed_rejected'
        elif cluster or near(stages['trigger'], t):
            reason = 'no_seed'
        else:
            reason = 'no_trigger'
        missed.append(dict(tick=float(t), stage=reason, lupin_hit=i in lhits,
                           nearest_mapped_delta=round(float(delta), 3), final=final, seed=seed,
                           cluster=cluster, trigger=near(stages['trigger'], t)))
    def summary(mask):
        return {name: np.quantile(z[mask], [.1, .5, .9]).round(3).tolist()
                for name, z in dict(peak=peak, amplitude=amp, rms=rms, cosine=cos).items()}
    times = sorted(t for k, ts in stages['final'].items() if k.split(':spatial:')[0] == parent for t in ts)
    return dict(scores=results, paired_hits_in_common=len(hits.keys() & lhits.keys()),
                triggered=triggered(b, ref, scale), template_version=unit.template_version,
                parent_sub_ms=int((np.diff(times) < .001*b.clock.rate_hz).sum()),
                spatial_split=target != parent, shift_p95=float(floor),
                lupin_cosine_median=float(np.median(lp_cos)), lupin_near_mapped=int((a<=3).sum()),
                hit_quantiles=summary(good), nonmatch_quantiles=summary(~good),
                excluded_by_lupin=dict(n=len(fp), origin=dict(Counter(row[1] for row in fp)),
                                       rival=sum(row[2] for row in fp), low=sum(row[3] for row in fp),
                                       missing_bank=sum(bool(row[8]) for row in fp),
                                       events=fp if key in ('m108', 'm14') else None),
                misses=dict(counts=dict(Counter(row['stage'] for row in missed)),
                            lupin_hits=sum(row['lupin_hit'] for row in missed),
                            events=missed if key == 'm57' else None))


def main(key):
    if key not in OPENED:
        raise ValueError('development cells only')
    b = voltage(key)
    fit = production(b)
    others = dict(mountainsort5=comparator(b), lupin=lupin(b))
    return analyze(key, b, fit, others, reference(key, b))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(main(sys.argv[1]), allow_nan=False))
