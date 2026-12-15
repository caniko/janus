"""Opened data only. From the sorter directory, with single-thread CPU settings:
PYTHONPATH=src:scripts:runs/sorrel-051 .venv/bin/python scripts/autopsy_v4.py V3 V4
V3 and V4 are the bio-v3 and recall-v4 qualification roots with sealed/ inputs,
KEY-opened.npy, KEY-other.json, identity.json and transient-{1,2,score}.json.
Optionally supply --refs with the four hash-verified *opened* v4 reference arrays
(KEY-opened.npy); otherwise read only those four preregistered assets for scoring.
All diagnostic output goes to stdout. Never import or invoke a new seal workflow.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

import benchmark_ring
import general_recall as opened
import identity_audit as identity
import neighborhood_audit
import paired_v3
import paired_v4
from benchmark_cpu import scores
from bio_diagnosis import snippets
from candidate_trace import coverage_count
from collision_audit import trains
from gensort.inference import _noise, explicit, footprint, transfer, wideband
from gensort.objective import HISTORY


V4 = ('kampff9', 'kampff14', 'boyden509', 'boyden513')
PANEL = (*opened.OPENED, *V4)
CURRENT = '40c915f'
ARMS = ('570a730', '5cfac5f', CURRENT, 'mountainsort5', 'lupin', 'probe')
MAD = .67448975


def load(path):
    return json.loads(Path(path).read_bytes())


def digest(series):
    return sha256(json.dumps(series, sort_keys=True).encode()).hexdigest()


def check(value, expected, label):
    if value != expected:
        raise ValueError(f'{label}: got {value}, expected {expected}')


def voltage(key, v3, v4):
    if key in V4:
        asset = paired_v4.protocol()['cases'][key]
        b, receipt = paired_v4.voltage(v4/'sealed', key, asset)
        check(receipt, load(paired_v4.SEALS)['sessions'][key]['input'], key)
        with np.load(v4/'sealed'/f'{key}.npz', allow_pickle=False) as z:
            raw = z['raw']
    elif key in opened.OPENED:
        b = opened.block_for(v3/'sealed', key)
        path = Path(f'runs/{key}-acquisition.npy') if key in opened.bio.OPENED else v3/'sealed'/f'{key}.npy'
        raw = np.load(path, mmap_mode='r', allow_pickle=False)
    else:
        raise ValueError('not an opened recording')
    check((raw.shape, b.start, b.stop, b.clock.rate_hz), ((900000, 32), 150, 449850, 15000.), key)
    return b, raw


def reference(key, v3, v4, refs):
    if key in V4:
        expected = load('verification/sealed_paired_v4.json')['sealed'][key]['cells']['1']
        if refs is None:
            times = paired_v4.reference(paired_v4.protocol()['cases'][key])[0]['1']
        else:
            times = np.load(refs/f'{key}-opened.npy', allow_pickle=False)
    elif key in opened.OPENED:
        expected = load('verification/general_recall_diagnosis_v4.json')['opened'][key]
        path = v3 if key in opened.bio.OPENED else v4
        times = np.load(path/f'{key}-opened.npy', allow_pickle=False)
    else:
        raise ValueError('not an opened reference')
    check(sha256(times).hexdigest(), expected['reference_sha256'], key)
    if not (150 <= times[0] <= times[-1] < 449850 and np.all(np.diff(times) > 0)):
        raise ValueError('invalid opened clock')
    return times


def baseline(key, b, fit, v3, v4):
    # The only active changes since 570a730 are identity-only. Undo them by
    # stable event ID, not by stripping suffixes from potentially moved winners.
    current = trains(fit.refinement.events)
    spatial = opened.stages(b, fit)['spatial']
    moves = {m['event']: m['previous'] for r in fit.discoveries for d in r.diagnostics
             for m in d.get('reassigned', ()) if 'previous' in m}
    previous = tuple(replace(e, unit_id=moves[e.event_id]) if e.event_id in moves else e
                     for e in fit.refinement.events)
    data = dict(zip(ARMS, (spatial, trains(previous), current)))
    if key in opened.bio.OPENED:
        data.update(load(v3/f'{key}-other.json'))
    else:
        root, manifest, historical = ((v4, paired_v4.SEALS, ('5cfac5f', CURRENT)) if key in V4
                                      else (v3, paired_v3.SEALS, ('570a730', '5cfac5f')))
        arms = load(manifest)['sessions'][key]['arms']
        for name, old in ((historical[0], 'baseline_'+historical[0]), (historical[1], 'production'),
                          ('mountainsort5', 'mountainsort5'), ('lupin', 'lupin')):
            payload = (root/'sealed'/f'{key}-{old}-1.json').read_bytes()
            check(sha256(payload).hexdigest(), arms[old]['sha256'], (key, old))
            recorded = json.loads(payload)['trains']
            if name in data:
                check(digest(data[name]), digest(recorded), (key, old))
            else:
                data[name] = recorded
    if key not in V4:
        check(digest(current), load(paired_v4.CONTROLS)['opened'][key]['digest'], key)
    return data, previous


def assign(ref, ticks, tol, retain=(), *, preferred=None):
    """Maximum hits, then preferred columns or retained rows, then minimum lag.

    Remove all infeasible columns first. Kampff contains overlapping reference
    windows; a vector of independent nearest-neighbor hits can double count.
    """
    t = np.asarray(ticks)
    a, b = np.searchsorted(t, ref-tol), np.searchsorted(t, ref+tol, side='right')
    ix = np.unique(np.concatenate([np.arange(i, j) for i, j in zip(a, b)]))
    cost = abs(ref[:, None]-t[ix])/tol
    reward = len(ref)+1
    if preferred is not None:
        weight = reward*preferred[ix]
    else:
        weight = reward*np.isin(np.arange(len(ref)), list(retain))[:, None]
    mat = np.where(cost <= 1, cost-reward**2-weight, 0.)
    rows, cols = linear_sum_assignment(mat)
    pairs = {int(i): int(ix[j]) for i, j in zip(rows, cols) if mat[i, j] < 0}
    check(len(pairs), coverage_count(ref, t, tol), 'union cardinality')
    if not set(retain) <= pairs.keys():
        raise ValueError('non-nested coverage')
    return pairs


def match(ref, series, tol):
    return {k: assign(ref, sorted(t), tol) for k, t in sorted(series.items())}


def score(ref, series):
    hits = match(ref, series, 3.)
    # Single-reference Hungarian tie order is lexicographic (independent_eval.hard).
    key = max(hits, key=lambda k: len(hits[k]), default=None)
    mapped = hits.get(key, {})
    if not mapped:
        key = None
    n, m, tp = len(ref), len(series.get(key, ())), len(mapped)
    # Augmenting a maximum single-train matching can change which references
    # it covers. Preserve its matched columns' count, not the original rows.
    ordered = sorted((x, k) for k, train in series.items() for x in train)
    t = [x for x, _ in ordered]
    preferred = np.array([k == key for _, k in ordered], dtype=bool)
    strict = assign(ref, t, 3., preferred=preferred)
    mapped = {i for i, j in strict.items() if preferred[j]}
    check(len(mapped), tp, 'mapped union hits')
    wide = assign(ref, t, 7.5, strict)
    row = dict(mapping=key, reference=n, mapped_events=m, tp=tp, precision=tp/m if m else None,
               recall=tp/n, f1=2*tp/(n+m), events=len(t), trains=len(series), sha256=digest(series))
    loose = match(ref, series, 7.5)
    diagnostic = len(loose.get(key, ()))
    row['same_mapping_05'] = dict(tp=diagnostic, precision=diagnostic/m if m else None,
                                  recall=diagnostic/n, f1=2*diagnostic/(n+m))
    for suffix, union, by_train in [('02', strict, hits), ('05', wide, loose)]:
        counts = Counter(i for h in by_train.values() for i in h)
        row['any_train_matches_'+suffix] = len(union)
        row['matching_trains_'+suffix] = sum(bool(h) for h in by_train.values())
        row['multi_train_coincidences_'+suffix] = sum(v > 1 for v in counts.values())
    row['gaps'] = dict(detection=n-len(strict), timing=len(wide)-len(strict), fragmentation=len(strict)-tp)
    return row, mapped, strict, wide


def verify_counts(key, rows):
    if key in V4:
        archive = load('verification/sealed_paired_v4.json')['sealed'][key]['scores']
        old = {k: a['cells']['1'] for k, a in archive.items()}
    else:
        old = load(paired_v4.CONTROLS)['opened'][key]['scores'].copy()
        old['baseline_570a730'] = opened.archive(key)['baseline_570a730']
    for name, record in old.items():
        arm = CURRENT if name == 'production' else name.removeprefix('baseline_')
        for field in ('tp', 'mapped_events', 'reference'):
            if field in record:
                check(rows[arm][field], record[field], (key, arm, field))
        if 'any_train' in record:
            check(rows[arm]['any_train_matches_02'], record['any_train'], (key, arm, 'any'))


def f1(row):
    return paired_v4.f1([row])


def table(ref, b, fit, data, key):
    info = paired_v4.snr(b, {'1': ref})['1']
    results = {k: score(ref, data[k]) for k in ARMS}
    rows = {k: r[0] for k, r in results.items()}
    verify_counts(key, rows)
    best = max(f1(rows[k]) for k in ('mountainsort5', 'lupin'))
    trace = fit.refinement.trace
    disputed = {e['event_id'] for t in trace for flag in t.get('flags', ())
                for e in flag['alternatives'][1]['contested']}
    diagnostics = dict(ambiguity_rate=sum(bool(t.get('flags')) for t in trace)/len(trace),
                       abstention_rate=len(disputed)/(len(fit.refinement.events)+len(disputed)),
                       truncated=sum(t.get('truncated', False) for t in trace))
    for arm in ARMS:
        rows[arm].update(dict.fromkeys(diagnostics) if arm in ('mountainsort5', 'lupin') else diagnostics)
    info.update(ref_count=len(ref), voltage_sha256=sha256(b.raw).hexdigest(), components=len(trace),
                identifiable=info['peak_sd'] >= 8 or best >= Fraction(1, 2), solvable=best >= Fraction(1, 2),
                scores=rows, gaps=rows[CURRENT]['gaps'])
    for arm in (CURRENT, 'probe'):
        rows[arm]['catastrophic'] = info['solvable'] and best-f1(rows[arm]) >= Fraction(1, 5)
    return info, results


def aggregate(cells):
    out = {}
    for tier in ('all', 'identifiable'):
        group = {k: c['scores'] for k, c in cells.items() if tier == 'all' or c['identifiable']}
        pooled = {}
        for arm in ARMS:
            rows = [s[arm] for s in group.values()]
            tp, m, n = [sum(r[f] for r in rows) for f in ('tp', 'mapped_events', 'reference')]
            mean = sum(map(f1, rows))/len(rows)
            pooled[arm] = dict(tp=tp, mapped_events=m, reference=n, precision=tp/m, recall=tp/n,
                               f1=float(paired_v4.f1(rows)), mean_f1=float(mean))
        for arm in (CURRENT, 'probe'):
            pooled[arm].update(catastrophic=[k for k, s in group.items() if s[arm]['catastrophic']],
                               pooled_pass=all(f1(pooled[arm]) >= f1(pooled[x]) for x in ('mountainsort5', 'lupin')),
                               mean_pass=(sum(f1(s[arm]) for s in group.values()) >= Fraction(3*len(group), 4)
                                          if tier == 'identifiable' else None))
        out[tier] = dict(cells=list(group), scores=pooled)
    return out


def standard(x):
    centered = x-np.median(x, axis=0)
    return centered/(np.median(abs(centered), axis=0)/MAD)


def spatial_white(z):
    background = z[np.max(abs(z), axis=1) <= 4.5]
    cov = background.T @ background / len(background)
    cov = .95*cov + .05*np.diag(cov.diagonal())
    return standard(solve_triangular(np.linalg.cholesky(cov), z.T, lower=True).T)


def quantiles(x):
    return dict(zip(('min', 'p25', 'median', 'p75', 'max'), np.percentile(x, [0, 25, 50, 75, 100]).tolist()))


def extrema(z, rate):
    peak = abs(z).max(axis=1)
    return dict(max=float(peak.max()), p999=float(np.quantile(peak, .999)),
                peaks_ge_5=len(find_peaks(peak, height=5, distance=3)[0]),
                peaks_ge_7=len(find_peaks(peak, height=7, distance=3)[0]), seconds=len(z)/rate)


def separation(z, t):
    # Apply integer circular offsets to the whole train, preserving the
    # fractional phase and ISIs. Include unrelated biological events in the null.
    peak = abs(z).max(axis=1)
    ticks = np.floor(t).astype(int)[:, None]+np.arange(-3, 5)
    valid = abs(ticks-t[:, None]) <= 3
    shifts = np.rint(np.arange(1000)*len(peak)/1000).astype(int)
    samples = peak[(ticks[None]+shifts[:, None, None]) % len(peak)]
    values = np.max(samples, axis=2, where=valid[None], initial=0.)
    true = values[0]
    null = values[1:]
    threshold = float(np.quantile(null, .999))
    return true, dict(true=quantiles(true), null_p999=threshold, null_windows=null.size,
                      median_minus_null=float(np.median(true)-threshold),
                      above_null=int((true > threshold).sum()), above_7=int((true >= 7).sum()),
                      shift_median_p=(1+int((np.median(null, axis=1) >= np.median(true)).sum()))/1000)


def footprint_stats(z, centers, radius):
    out = []
    for t in centers:
        start, stop = int(np.ceil(t-radius)), int(np.floor(t+radius))+1
        x = z[start:stop]
        spread = abs(x).max(axis=0)
        ch = int(spread.argmax())
        index = start+int(abs(x[:, ch]).argmax())
        # Count alternating suprathreshold lobes on the peak contact.
        lobe = z[max(0, index-2*radius):index+2*radius+1, ch]
        signs = np.sign(lobe[abs(lobe) > 2])
        polarity = 'positive' if z[index, ch] > 0 else 'negative'
        out.append(dict(peak_sd=float(spread[ch]), channel=ch, lag=float(index-t), polarity=polarity,
                        triphasic=bool(np.count_nonzero(np.diff(signs)) >= 2),
                        channels_gt=[int((spread > a).sum()) for a in (2, 3, 5)],
                        contacts_gt_3=np.flatnonzero(spread > 3).tolist(),
                        group_mask=sum(1 << int(i) for i in np.flatnonzero(spread.reshape(-1, 4).max(1) > 3))))
    return out


def around(values, t, radius=3.):
    a = np.searchsorted(values, t-radius)
    return slice(a, np.searchsorted(values, t+radius, side='right'))


def discovery(b, fit, ref, cmr, group):
    # Replay the exact per-channel AR(1) score with and without CMR. The
    # covariance-whitened PCA happens *after* this 5 SD local-max gate.
    valid = b.valid.all(axis=1)
    original = np.empty_like(cmr)
    actual = np.empty_like(cmr)
    for j, r in enumerate(fit.discoveries):
        ix = slice(4*j, 4*j+4)
        original[:, ix] = _noise(b.raw[:, ix], valid, 15)[2]
        prepared, _, actual[:, ix], _ = _noise(cmr[:, ix], valid, 15)
        np.testing.assert_allclose(prepared['covariance'], r.noise['covariance'], rtol=1e-12)
    candidates = sorted((c['sample_index'], j, c['status']) for j, r in enumerate(fit.discoveries)
                        for c in r.candidates)
    centers = np.array([x[0] for x in candidates])
    triggers = np.sort([c.get('trigger_index', c['sample_index']) for r in fit.discoveries for c in r.candidates])
    active = {u.unit_id for u in fit.units}
    p1_events = sorted((e.sample_index, e.unit_id) for r in fit.discoveries for e in r.events)
    p1_ticks = np.array([s for s, _ in p1_events])
    out = []
    for t in ref:
        sl = slice(int(np.ceil(t-3))-b.start, int(np.floor(t+3))+1-b.start)
        aligned = candidates[around(centers, t)]
        p1 = [name for _, name in p1_events[around(p1_ticks, t)]]
        out.append(dict(ar_pre=float(abs(original[sl]).max()), ar_post=float(abs(actual[sl]).max()),
                        ar_local=float(abs(actual[sl, 4*group:4*group+4]).max()),
                        triggers=len(triggers[around(triggers, t)]), aligned=Counter(x[2] for x in aligned),
                        p1=p1, retained_atoms=[k for k in p1 if k in active]))
    return out


def projections(b, fit, ref):
    # Same computation as transfer._score_proposals; retain subthreshold
    # maxima, which the production trace intentionally does not store.
    y = b.voltage()
    y -= np.median(y, axis=0)
    white = transfer._innovations(y, b, fit.noise)
    parents = {u.unit_id for r in fit.discoveries for u in r.units}
    ticks = np.floor(ref-b.start).astype(int)[:, None]+np.arange(-3, 5)
    valid = abs(ticks+b.start-ref[:, None]) <= 3
    margins = np.full((2, len(ref)), -np.inf)
    out = [{} for _ in ref]
    proposals = []
    for unit, c in zip(fit.units, fit.coefficients, strict=True):
        if unit.unit_id not in parents:
            continue
        wave = transfer.integer_kernel(unit, c)
        edge = len(wave)//2+2+HISTORY
        padded = np.pad(wave, ((HISTORY, HISTORY), (0, 0)))
        op = fit.noise.condition(np.ones(padded.shape, bool))
        kernel = np.pad(next(op.whiten(torch.from_numpy(padded))).numpy(), ((HISTORY, 0), (0, 0)))
        norm = np.linalg.norm(kernel)
        if not norm:
            continue
        kernel /= norm
        s = transfer.projection(white, kernel, 'reference')
        sigma = np.median(abs(s-np.median(s)))/MAD
        floor = max(.25*norm, 7*sigma)
        peaks = find_peaks(s, height=floor, distance=3)[0]
        proposals.extend((s[t], int(t), unit, kernel, float(min(s[t]/norm, 4.)))
                         for t in peaks if edge <= t < len(s)-edge)
        local = np.zeros(len(s), bool)
        local[find_peaks(s)[0]] = True
        for j, mask in enumerate((valid, valid & local[ticks])):
            diff = np.where(mask, (s[ticks]-floor)/sigma, -np.inf)
            for i in np.flatnonzero(diff.max(axis=1) > margins[j]):
                t = int(ticks[i, diff[i].argmax()])
                margins[j, i] = diff[i].max()
                out[i][('sample', 'peak')[j]] = dict(atom=unit.unit_id, tick=t+b.start,
                                                    sd=float(s[t]/sigma), floor_sd=float(floor/sigma),
                                                    margin_sd=float(margins[j, i]))
    primary = transfer._select_seeds(b, proposals)
    reserved = {k for row in fit.refinement.trace for k in row.get('reserved', {})}
    if primary != [e for e in fit.seeds if e.event_id not in reserved]:
        raise ValueError('proposal reconstruction changed primary seeds')
    times = np.sort([p[1]+b.start for p in proposals])
    for t, row in zip(ref, out):
        row['proposals'] = len(times[around(times, t)])
    return out


def funnel(seeds, projection, trace, winners, strict, wide):
    won = [i for i in seeds if i in winners]
    # Every complete component tries all primaries together, even when
    # the beam never considers an individual seed on its own.
    singleton = {i: a['score'] for i in seeds for a in trace[i].get('alternatives', ())
                 if a['ids'] == [i]}
    truncated = [i for i in seeds if trace[i].get('truncated')]
    withheld = [i for i in seeds if i in trace[i].get('profile_selected', ()) and i not in winners]
    if strict:
        stage = 'covered'
    elif wide:
        stage = 'timing_only'
    elif withheld:
        stage = 'withheld'
    elif won:
        stage = 'competing_reference'
    elif seeds:
        stage = 'truncated_no_singleton' if truncated and not singleton else 'refine_rejected'
    elif projection['proposals']:
        stage = 'seed_competition'
    elif 'peak' not in projection:
        stage = 'no_local_peak'
    elif projection['peak']['margin_sd'] < 0:
        stage = 'below_projection_floor'
    else:
        stage = 'peak_distance_or_edge'
    trials = {}
    if not strict:
        for i in seeds:
            if i in winners:
                continue
            row = trace[i]
            best = min((a for a in row['alternatives'] if i in a['ids']),
                       key=lambda a: a['score'], default=None)
            trials[i] = dict(component_size=len(row['ids']), winner=row['selected'],
                             best_subset=best['ids'] if best else None,
                             subset_delta=best['score']-row['after'] if best else None,
                             singleton_delta=singleton[i]-row['after'] if i in singleton else None)
    return dict(stage=stage, seeds=seeds, won=won, singletons=len(singleton), truncated=len(truncated),
                withheld=len(withheld), rejected_trials=trials, projection=projection)


def detection(b, raw, fit, ref, results):
    t = ref-b.start
    sd = np.median(abs(b.raw), axis=0)/MAD
    sta = snippets(b, ref).mean(axis=0)/sd
    group = int(abs(sta).max(axis=0).argmax())//4
    x = standard(b.raw)
    cmr = b.raw-np.median(b.raw, axis=1, keepdims=True)
    cmr -= np.median(cmr, axis=0)
    z = standard(cmr)
    raw_stats = footprint_stats(standard(raw.astype(float)), 2*ref, 6)
    before = footprint_stats(x, t, 3)
    after = footprint_stats(z, t, 3)
    p1 = discovery(b, fit, ref, cmr, group)
    proj = projections(b, fit, ref)
    whitened = spatial_white(x)
    local = z[:, 4*group:4*group+4]
    measurements = {k: separation(y, t) for k, y in
                    [('full', x), ('cmr', z), ('local', x[:, 4*group:4*group+4]),
                     ('local_cmr', local), ('white', whitened)]}
    winners = {e.event_id for e in fit.refinement.events}
    trace = {k: row for row in fit.refinement.trace for k in row['ids']}
    _, mapped, strict, wide = results[CURRENT]
    seed_times = {e.event_id: e.sample_index for e in fit.seeds}
    ordered = np.array([e.sample_index for e in fit.seeds])
    rows = []
    for i, center in enumerate(ref):
        sl = slice(int(np.ceil(t[i]-3)), int(np.floor(t[i]+3))+1)
        seeds = [e.event_id for e in fit.seeds[around(ordered, center)]]
        row = funnel(seeds, proj[i], trace, winners, i in strict, i in wide)
        # A wider assignment can exchange events between close references
        # (Kampff c14). Never splice two different matchings into one list.
        for field, pairs in (('hit_02', strict), ('hit_05', wide)):
            if i in pairs:
                e = fit.refinement.events[pairs[i]]
                row[field] = dict(event=e.event_id, train=e.unit_id, seed_lag=float(seed_times[e.event_id]-center),
                                  fitted_lag=float(e.sample_index+e.fractional_offset-center))
        row.update(tick=float(center), mapped=i in mapped, lupin=i in results['lupin'][2],
                   lupin_mapped=i in results['lupin'][1], raw=raw_stats[i], band=before[i], cmr=after[i],
                   l2_before=float(np.linalg.norm(b.raw[sl])), l2_after=float(np.linalg.norm(cmr[sl])),
                   local_sd=float(measurements['local'][0][i]),
                   local_cmr_sd=float(measurements['local_cmr'][0][i]),
                   white_sd=float(measurements['white'][0][i]), discovery=p1[i])
        rows.append(row)
    strata = {}
    for name, ids in [('all', range(len(ref))), ('production', strict), ('lupin', results['lupin'][2]),
                      ('lupin_only', results['lupin'][2].keys()-strict.keys()),
                      ('missed', set(range(len(ref)))-strict.keys())]:
        subset = [rows[i] for i in sorted(ids)]
        if not subset:
            continue
        strata[name] = dict(n=len(subset), stages=Counter(r['stage'] for r in subset),
                            band=quantiles([r['band']['peak_sd'] for r in subset]),
                            cmr=quantiles([r['cmr']['peak_sd'] for r in subset]),
                            white=quantiles([r['white_sd'] for r in subset]),
                            l2_ratio=quantiles([r['l2_after']/r['l2_before'] for r in subset]),
                            lost_ar_floor=sum(r['discovery']['ar_pre'] >= 5 > r['discovery']['ar_post'] for r in subset),
                            ar_ge_5=sum(r['discovery']['ar_post'] >= 5 for r in subset),
                            p1=sum(bool(r['discovery']['p1']) for r in subset),
                            in_truncated_component=sum(bool(r['truncated']) for r in subset))
    check(sum(v for k, v in strata['all']['stages'].items() if k != 'covered'),
          results[CURRENT][0]['gaps']['detection'], 'funnel')
    parents = {a.unit_id for r in fit.discoveries for a in r.units}
    discovery_groups = []
    for r in fit.discoveries:
        centers = np.fromiter((c['sample_index'] for c in r.candidates), int, len(r.candidates))
        counts = Counter()
        for tick in ref:
            window = r.candidates[around(centers, tick)]
            counts.update({c['cluster'] for c in window if 'cluster' in c})
        discovery_groups.append(dict(status=r.status, triggers=len(r.candidates),
                                     clusters=[dict(d, reference_windows=counts[d['label']])
                                               for d in r.diagnostics if 'label' in d]))
    return dict(sta_group=group, n_atoms=sum(u.unit_id in parents for u in fit.units),
                groups=discovery_groups,
                shared_transient_enabled=False, guard_hits=sum(bool(r['withheld']) for r in rows),
                invalid_frames=int((~b.valid.all(axis=1)).sum()), strata=strata,
                separation={k: v[1] for k, v in measurements.items()}, spikes=rows)


def mean_waves(b, series):
    radius = round(.00053*b.clock.rate_hz)
    return {k: snippets(b, np.asarray(t), radius).mean(axis=0) for k, t in series.items() if t}


def cosine(a, b):
    return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def similarity(a, b, rate):
    # Interpolate half-tick offsets with zero extension on a common padded
    # grid. Lag is descriptive only; no event ever changes time.
    h = int(np.ceil(.0003*rate))
    y = np.pad(b, ((2*h, 2*h+1), (0, 0)))
    padded = np.pad(a, ((h, h), (0, 0)))
    scores = []
    for half in range(-int(.0006*rate), int(.0006*rate)+1):
        j = h+half//2
        x = y[j:j+len(padded)]
        if half % 2:
            x = .5*(x+y[j+1:j+1+len(padded)])
        scores.append((cosine(padded, x), -abs(half), half/2))
    best, _, lag = max(scores)
    return dict(cosine=cosine(a, b), aligned=best, lag=lag,
                norm_ratio=float(np.linalg.norm(b)/np.linalg.norm(a)),
                spatial_cosine=cosine(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)))


def ccg(a, b, rate):
    t = np.asarray(b)
    # Count every pair, not just the nearest event. Equal-width central
    # expectation from the two 1-10 ms flanks. Require enough observations.
    bins = np.array([-10., -1., 1., 10.])*.001*rate
    counts = np.diff(np.searchsorted(t, np.asarray(a)[:, None]+bins), axis=1).sum(axis=0)
    left, center, right = counts.tolist()
    expected = (left+right)/9
    dip = expected >= 2 and center <= .2*expected
    burst = center == 0 and max(left, right) >= 8 and max(left, right) >= 3*min(left, right)
    return dict(left=left, center=center, right=right, expected=expected, dip=dip, burst=burst)


def origins(fit):
    if not hasattr(fit, 'discoveries'):
        return {e.event_id: 0 for e in fit.seeds}
    groups = {u.unit_id: i for i, d in enumerate(fit.discoveries) for u in d.units}
    return {e.event_id: groups[e.unit_id] for e in fit.seeds}


def consolidate(b, fit):
    """Fixed blind probe. The only inputs are measured voltage and frozen winners."""
    events = fit.refinement.events
    rate = b.clock.rate_hz
    original = trains(events)
    groups = origins(fit)
    means = mean_waves(b, original)
    labels = [e.unit_id for e in events]
    ticks = np.array([e.sample_index+e.fractional_offset for e in events])
    near = defaultdict(list)
    for i, t in enumerate(ticks):
        for j in range(i+1, np.searchsorted(ticks, t+.0003*rate, side='right')):
            if labels[i] != labels[j] and groups[events[i].event_id] != groups[events[j].event_id]:
                a, c = sorted((i, j), key=labels.__getitem__)
                near[labels[a], labels[c]].append((a, c))
    # Simultaneity alone would destroy true collisions. Suppress only
    # repeated, waveform-compatible aliases; retain the better-supported ID.
    rejected = set()
    aliases = []
    for (a, c), pairs in sorted(near.items()):
        if len(pairs) < 3:
            continue
        sim = similarity(means[a], means[c], rate)
        if sim['aligned'] < .90:
            continue
        aligned = [(i, j) for i, j in pairs if abs(ticks[j]-ticks[i]+sim['lag']) <= rate*.0001]
        if min(len({p[q] for p in aligned}) for q in (0, 1)) < 3:
            continue
        drop = []
        for i, j in aligned:
            if i in rejected or j in rejected:
                continue
            loser = j if len(original[a]) >= len(original[c]) else i
            rejected.add(loser)
            drop.append(events[loser].event_id)
        if drop:
            aliases.append(dict(pair=[a, c], dropped=drop, **sim))
    series = trains(e for i, e in enumerate(events) if i not in rejected)
    if rejected:
        means = mean_waves(b, series)
    edges = {}
    for a, c in combinations(sorted(series), 2):
        if min(len(series[a]), len(series[c])) < 8:
            continue
        sim = similarity(means[a], means[c], rate)
        if sim['aligned'] < .90:
            continue
        stats = ccg(series[a], series[c], rate)
        if stats['dip'] or stats['burst']:
            edges[a, c] = dict(pair=[a, c], ccg=stats, **sim)
    # Complete link: no transitive bridge across an incompatible pair.
    sets = {k: {k} for k in series}
    merges = []
    for (a, c), edge in sorted(edges.items(), key=lambda p: -p[1]['aligned']):
        left, right = sets[a], sets[c]
        if left is right or not all(tuple(sorted((i, j))) in edges for i in left for j in right):
            continue
        merged = left | right
        for k in merged:
            sets[k] = merged
        merges.append(edge)
    parents = {k: min(v, key=lambda x: (-len(series[x]), x)) for k, v in sets.items()}
    final = defaultdict(list)
    for k, t in series.items():
        final[parents[k]].extend(t)
    return {k: sorted(v) for k, v in final.items()}, series, dict(
        simultaneous_pairs=sum(map(len, near.values())), removed=len(rejected), aliases=aliases,
        merges=merges, joined={k: v for k, v in parents.items() if k != v})


def parent(key):
    return key.removesuffix(':consensus').split(':waveform:')[0].split(':spatial:')[0]


def cross_audit(b, fit, previous, target):
    """Replay the actual anchor order, including claims on earlier targets.

    An anchor that fails before voting has no refractory/vote decision. Check
    every accepted claim against the frozen assignment before attributing misses.
    """
    events = fit.refinement.events
    times = np.array([e.sample_index-b.start+e.fractional_offset for e in events])
    groups = {u.unit_id: j for j, r in enumerate(fit.discoveries) for u in r.units}
    source = origins(fit)
    labels = [e.unit_id for e in previous]
    valid = np.flatnonzero((times >= 9) & (times < len(b.raw)-10))
    by_label = defaultdict(list)
    for i in valid:
        by_label[labels[i]].append(i)
    anchors = []
    audit = dict(target=target, support=len(by_label[target]), stop='anchor_support')
    for name, ix in by_label.items():
        if len(ix) < 16:
            continue
        x = footprint._windows(b, times[ix], 5).reshape(len(ix), -1)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        np.divide(x, norms, out=x, where=norms > 0)
        means = np.stack([part.mean(axis=0) for part in np.array_split(x, 2)])
        strength = np.linalg.norm(means, axis=1)
        if name == target:
            audit.update(strength=strength.tolist(), stop='anchor_strength')
        if strength.min() < .85:
            continue
        means /= strength[:, None]
        corr = float(means[0] @ means[1])
        if name == target:
            audit.update(half_cosine=corr, stop='anchor_correlation')
        if corr >= .95:
            anchors.append((-strength.min(), name, means))
    anchors.sort(key=lambda row: row[:2])
    best = np.zeros((len(times), len(anchors)))
    if anchors:
        bank = np.concatenate([a[2] for a in anchors]).T
        for start in range(0, len(valid), 512):
            ix = valid[start:start+512]
            windows = footprint._windows(b, times[ix], 9)
            for offset in range(9):
                x = windows[:, offset:offset+11].reshape(len(ix), -1)
                norm = np.linalg.norm(x, axis=1, keepdims=True)
                scores = (x @ bank).reshape(len(ix), -1, 2).min(axis=2)
                np.divide(scores, norm, out=scores, where=norm > 0)
                best[ix] = np.maximum(best[ix], scores)
    claimed = np.zeros(len(times), bool)
    final = labels.copy()
    details = {}
    for j, (_, name, _) in enumerate(anchors):
        hits = np.flatnonzero(best[:, j] >= .80)
        if name == target:
            audit.update(claims=len(hits), stop='claim_count')
            details = {i: dict(score=float(s), guard='correlation' if s < .80 else 'claim_count')
                       for i, s in enumerate(best[:, j])}
        if len(hits) < 24:
            continue
        taken = claimed.copy()
        chosen = []
        for i in sorted(hits, key=lambda n: -best[n, j]):
            if taken[i]:
                if name == target:
                    details[i]['guard'] = 'earlier_claim' if claimed[i] else 'refractory'
                continue
            chosen.append(i)
            taken[around(times, times[i], 15.)] = True
        group = groups[parent(name)]
        raw = Counter(source[events[i].event_id] for i in chosen)
        votes = [i for i in chosen if source[events[i].event_id] == groups[parent(labels[i])]]
        counts = Counter(source[events[i].event_id] for i in votes)

        def passes(indices, tally):
            return (sum(labels[i] == name for i in indices) >= 8
                    and sum(n >= 8 for g, n in tally.items() if g != group) >= 2)

        accepted = passes(votes, counts)
        if name == target:
            guard = 'accepted' if accepted else ('vote_origin' if passes(chosen, raw) else 'vote_count')
            audit.update(stop=guard, chosen=len(chosen), votes=dict(counts), pre_filter=dict(raw),
                         own=sum(labels[i] == name for i in votes))
            for i in chosen:
                details[i].update(guard=guard, eligible_vote=i in votes)
        if accepted:
            for i in chosen:
                final[i] = name+':consensus'
                claimed[i] = True
    if final != [e.unit_id for e in events]:
        raise ValueError('cross-origin replay changed assignments')
    return audit, details


def fragmentation(b, fit, previous, ref, result):
    row, _, strict, _ = result
    events = fit.refinement.events
    ticks = np.array([e.sample_index+e.fractional_offset for e in events])
    target = row['mapping']
    # Match score's column order even for identical fitted times.
    order = sorted(range(len(events)), key=lambda j: (ticks[j], events[j].unit_id))
    strict = {i: order[j] for i, j in strict.items()}
    anchor = target.removesuffix(':consensus')
    audit, details = cross_audit(b, fit, previous, anchor)
    group = {u.unit_id: j for j, r in enumerate(fit.discoveries) for u in r.units}
    owner = group[parent(target)]
    seeds = {e.event_id: e.unit_id for e in fit.seeds}
    rivals = {m['event'] for r in fit.discoveries for d in r.diagnostics
              for m in d.get('reassigned', ()) if 'previous' not in m}
    series = trains(events)
    waves = mean_waves(b, series)
    children = {}
    rows = []
    for i in [i for i in sorted(strict) if events[strict[i]].unit_id != target]:
        j = strict[i]
        e = events[j]
        key = e.unit_id
        assert key != target
        if key not in children:
            sim = similarity(waves[target], waves[key], b.clock.rate_hz)
            children[key] = dict(**sim, events=len(series[key]), ccg=ccg(series[target], series[key], b.clock.rate_hz),
                                 spatial_change=sim['spatial_cosine'] < .85,
                                 waveform=('scale_or_lag' if sim['aligned'] >= .90 else
                                           'different' if sim['aligned'] < .85 else 'intermediate'))
        ix = around(ticks, ref[i])
        rivals_here = [n for n in range(ix.start, ix.stop) if events[n].unit_id != key and abs(ticks[n]-ticks[j]) <= 4.5]
        original = seeds[e.event_id]
        prior = previous[j].unit_id
        source_group = group[original]
        if rivals_here:
            bucket = 'multi_train'
        elif source_group != owner:
            bucket = 'cross_group'
        elif e.event_id in rivals:
            bucket = 'within_rival'
        elif original != parent(target):
            bucket = 'within_distinct_parent'
        elif prior.split(':waveform:')[0] != anchor.split(':waveform:')[0]:
            bucket = 'within_spatial'
        elif prior != anchor:
            bucket = 'within_waveform'
        else:
            bucket = 'within_consensus_residue'
        rows.append(dict(tick=float(ref[i]), event=e.event_id, fitted=float(ticks[j]), train=key,
                         seed=original, pre_cross=prior, rival_move=e.event_id in rivals, origin=source_group,
                         bucket=bucket, co_hits=[dict(train=events[n].unit_id, tick=float(ticks[n]),
                                                     origin=group[seeds[events[n].event_id]]) for n in rivals_here],
                         cross=details.get(j, dict(guard=audit['stop']))))
    check(len(rows), row['gaps']['fragmentation'], 'unmapped partition')
    return dict(mapped=target, mapped_group=owner, anchor=audit, children=children,
                buckets=Counter(r['bucket'] for r in rows),
                cross_guards=Counter(r['cross']['guard'] for r in rows if r['bucket'] == 'cross_group'),
                waveform=Counter(children[r['train']]['waveform'] for r in rows),
                multi_origin=sum(any(h['origin'] != r['origin'] for h in r['co_hits']) for r in rows),
                spikes=rows)


def control(b, fit, ref, tags, expected):
    base = trains(fit.refinement.events)
    check(digest(base), expected, 'control baseline')
    merged, _, actions = consolidate(b, fit)
    if tags is None:
        before, after = [identity.hard(ref, series, 4.) for series in (base, merged)]
    else:
        before, after = [scores(ref, series, b.clock.rate_hz, tags) for series in (base, merged)]
    # Track independently mapped reference identities, not merely aggregate
    # recall: a join of two such IDs is a false merge even if F1 increases.
    mapping = before['mapping']
    targets = {k: actions['joined'].get(v, v) for k, v in mapping.items()}
    false = [[a, c] for a, c in combinations(targets, 2) if targets[a] == targets[c]]
    return dict(before=before, after=after, unchanged=base == merged, false_merges=false,
                lost_tp=before['tp']-after['tp'], actions=actions)


def noise_control(b):
    from scipy.ndimage import maximum_filter1d
    fit = wideband.production(b)
    x = standard(b.raw)
    out = {'events': len(fit.refinement.events), 'channels': x.shape[1]}
    for label, z in [('unwhitened', x), ('white', spatial_white(x))]:
        peak = abs(z).max(axis=1)
        out[label] = extrema(z, b.clock.rate_hz)
        width = 2*round(.0002*b.clock.rate_hz)+1
        out[label]['window_p999'] = float(np.quantile(maximum_filter1d(peak, width, mode='wrap'), .999))
    return out


def controls(v4):
    checks = load(paired_v4.CONTROLS)['checks']
    source = (v4/'identity.json').read_bytes()
    check(sha256(source).hexdigest(), checks['identity']['sha256'], 'identity matrix')
    records = json.loads(source)
    audited, hybrid, ring, noise = {}, {}, {}, {}
    for key, b, wide in identity.cases():
        if wide:
            continue
        seed, case = key.split(':')
        fit = explicit.fit(b)
        ref = identity.fixture(int(seed), case)[1]
        audited[key] = control(b, fit, ref, None, records[key]['trains_sha256'])
        if case == 'noise':
            noise[key] = noise_control(b)
    for key, b, ref, tags in identity.injections():
        audited[key] = control(b, wideband.sort_ring(b), ref, tags, records[key]['trains_sha256'])
        hybrid[key] = control(b, wideband.production(b), ref, tags, checks['hybrid'][key]['digest'])
    for key in ('730217', '730219'):
        b, ref, tags = benchmark_ring.inject(benchmark_ring.dandi(), int(key))
        ring[key] = control(b, wideband.production(b), ref, tags, checks['ring'][key]['sha256'])
    for name in ('common', 'white', 'transient'):
        for seed in (0, 80917):
            key = f'{name}:{seed}'
            b = neighborhood_audit.fixture(name, seed)[0]
            noise[key] = noise_control(b)
    check(set(audited), set(records), 'identity cases')
    check(set(hybrid), set(checks['hybrid']), 'hybrid controls')
    check({k: noise[k]['events'] for k in checks['noise']}, checks['noise'], 'noise parity')
    for part, expected in checks['shared_transient']['sha256'].items():
        check(sha256((v4/f'transient-{part}.json').read_bytes()).hexdigest(), expected, 'shared replay')
    return dict(identity=audited, hybrid=hybrid, ring=ring, noise=noise,
                shared_transient_archived=checks['shared_transient'])


def analyze(key, b, raw, fit, args):
    data, previous = baseline(key, b, fit, args.v3, args.v4)
    data['probe'], dedup, actions = consolidate(b, fit)
    ref = reference(key, args.v3, args.v4, args.refs)
    info, results = table(ref, b, fit, data, key)
    actions['dedup_only'] = score(ref, dedup)[0]
    info['probe'] = actions
    info['detection'] = detection(b, raw, fit, ref, results)
    if info['gaps']['fragmentation']:
        info['fragmentation'] = fragmentation(b, fit, previous, ref, results[CURRENT])
    return info


def worker(task):
    key, args = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if key == 'controls':
        return controls(args.v4)
    b, raw = voltage(key, args.v3, args.v4)
    return analyze(key, b, raw, wideband.production(b), args)


def report(cells, controls):
    check(tuple(cells), PANEL, 'panel')
    return dict(
        solver=paired_v3.git('rev-parse', CURRENT).decode().strip(),
        runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        method=dict(
            command=__doc__, scope='ADR-29 opened development only. No timing corrections or unions for credit.',
            clock='All 32 channels in file order. First 900000 frames at 30 kHz, spike_band, ticks [150,449850) at 15 kHz.',
            arms='Frozen production. 570a730 = replay spatial split on original winners; 5cfac5f = before cross-origin moves. Check archived train hashes where available and all prior count scores. MS5 and seeded Lupin from opened predictions.',
            matching='02/05 = 3/7.5 ticks. Maximum one-to-one counts. For overlapping windows preserve mapped then strict reference membership before minimizing lag. Each hit field gives its own union assignment, not necessarily the mapped train. Coincidences count references matched by multiple trains separately. Timing is a subset of detection.',
            diagnostics='Unchanged solver trace for all identity-only arms. Truncated counts incomplete subset searches, not necessarily lost spikes. Null diagnostics for external comparators.',
            voltage='Zero-based contacts; groups of four. Native samples within 0.2 ms. Channel median and MAD/0.67448975 per view. Raw lag in 30 kHz frames. channels_gt: 2,3,5 SD. Triphasic flag: >=2 sign changes of >2 SD lobes within 0.4 ms of peak. L2 on spike band in nominal uV. Local group fixed by STA peak for description only.',
            white='Full spike band, excluding rows above 4.5 MAD SD on any contact for covariance, 5% diagonal shrinkage, Cholesky solve in file order, rescale MAD. Not production AR whitening. Null = pooled window maxima at 999 equally spaced integer circular shifts of the entire reference train. Includes biological activity; not a pure noise estimate. Noise controls use all frames and matched windows.',
            funnel='AR pre/post: counterfactual before CMR and actual after, not candidate vetoes. P1 trains a dictionary, not a serial event gate. Margin = (matched score - max(7 sigma, 0.25 norm))/sigma at best strict peak and sample. Exclusive order: strict, wider-only, withheld, competing hit, truncated without any singleton or refine reject, seed competition, no peak/below floor/distance. Trial deltas vs winning loss; subset includes neighbors, singleton is seed alone if evaluated. No causal inference from truncation.',
            splits='Representative by one-to-one strict union. Multi-train first: another train also within strict window and <=0.3 ms away. Then original group vs mapped anchor, prior rival, distinct P1 parent, spatial split, waveform mode or consensus residue. Co-hits are candidates, not proof of one neuron. Cross guards concern the mapped anchor; no vote decision if it failed the support or stability tests.',
            waves='Full-probe unscaled voltage means +/-8 ticks, normalized cosine at zero and best half-tick lag within 0.3 ms. Spatial cosine uses per-channel L2. Aligned <0.85 different, >=0.90 scale/lag compatible; neither proves identity.',
            probe='No labels. Suppress weaker-support cross-group duplicates only with >=3 repeated aligned pairs (0.3 ms, residual <=0.1 ms) and cosine >=0.90. Recompute means; complete-link joins require >=8 events each, cosine >=0.90, and central +/-1 ms CCG <=20% of flanks (>=2 expected) or zero central and >=8 directional flank pairs at >=3:1 asymmetry (1-10 ms). No retiming.',
            controls='Identity: original explicit/stock ring 34 including eight injections. Hybrid: production on those eight. False merge = joining two previously mapped reference IDs. Also report event parity and lost hits; unchanged does not imply perfect sorting. Shared-transient matrix hash checked, not refitted.'),
        pooled=aggregate(cells), cells=cells, controls=controls)


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v3', type=Path)
    parser.add_argument('v4', type=Path)
    parser.add_argument('--refs', type=Path)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    paired_v3.verify_solver(CURRENT)
    tasks = [(key, args) for key in (*PANEL, 'controls')]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(worker, tasks))
    result = report(dict(zip(PANEL, rows[:-1], strict=True)), rows[-1])
    json.dump(result, sys.stdout, allow_nan=False, default=scalar, indent=1)
    print()


if __name__ == '__main__':
    main()
