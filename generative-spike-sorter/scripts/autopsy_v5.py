"""Read-only ADR-32 replay. From the sorter directory, single-thread CPU:
PYTHONPATH=src:scripts:runs/sorrel-051 .venv/bin/python scripts/autopsy_v5.py
The qualification portal holds the original voltage, predictions and opened
arrays (including the four retired KEY-opened.npy files in 2026-12-15-janus-v6).
No network, reference-dependent fit, new detection, time shift or solver edit.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.distance import cdist

import autopsy_v4 as old
from gensort.inference import footprint as fp, wideband as wb
from kiasort_handoff.ingest_kiasort import OPENED, QUALIFICATION, indexed, reference
from paired_v5 import ARMS, metrics


MANIFEST = indexed(OPENED)
V3, V4, PRE, V5 = (QUALIFICATION / name for name in (
    '2026-12-14-bio-v3', '2026-12-14-recall-v4', '2026-12-15-preseal-v5', '2026-12-15-janus-v5'))
RETIRED = old.load('verification/sealed_paired_v5.json')
PRIOR = old.load('verification/opened_comparators_v5.json')['cells']
SOLVER = RETIRED['candidate']
PROBES = ('strict_consensus', 'predictive_core')


def voltage(key):
    row = MANIFEST[key]
    if key in RETIRED['sealed'] or key in old.V4:
        folder = V5 if key in RETIRED['sealed'] else V4
        with np.load(folder / 'sealed' / f'{key}.npz', allow_pickle=False) as data:
            raw, xyz = data['raw'], data['xyz']
    else:
        path = Path('runs') / f'{key}-acquisition.npy'
        if not path.exists():
            path = V3 / 'sealed' / f'{key}.npy'
        raw = np.load(path, allow_pickle=False, mmap_mode='r')
        with (PRE / 'provenance-headers.jsonl').open() as headers:
            header = next(r['header'] for r in map(json.loads, headers) if r['asset']['path'] == row['path'])
        xyz = np.column_stack([header['values']['/general/extracellular_ephys/electrodes/'+c] for c in 'xyz'])
    old.check(sha256(raw).hexdigest(), row['source_sha256'], key)
    old.check(sha256(xyz).hexdigest(), row['xyz_sha256'], key)
    n, d = raw.shape
    source = wb.Block(wb.Clock(key, 'adc', n, 0., row['sample_rate_hz']), 0,
                      tuple(map(str, range(d))), tuple(str(i//4) for i in range(d)),
                      raw, np.ones_like(raw, dtype=bool), (row['conversion_uv'],)*d, (row['offset_uv'],)*d)
    return wb.spike_band(source), xyz


def clock(e):
    return e.sample_index + e.fractional_offset


def replay(block):
    """Observe calls in one process. Snapshot mutable assignment maps before the next stage."""
    trace = dict(rivals={}, ownership={}, cross={}, duplicates={}, modes={}, folds=[])
    original = wb.split_footprints

    def observe(frame, action, result):
        code = frame.f_code
        if code not in observed:
            return
        local = frame.f_locals
        if action == 'call':
            if code is fp._resolve_rivals.__code__:
                trace['split'] = local['assignments'].copy()
            elif code is fp._cross_origin.__code__:
                trace['rivals'] = local['assignments'].copy()
            return
        if action != 'return':
            return
        if code is fp._modes.__code__:
            trace['folds'].append(list(map(len, result)))
        elif code is fp._templates.__code__:
            site = int(frame.f_back.f_locals['channel'])
            trace['modes'][site] = dict(fold_sizes=trace['folds'][-2:], replicated_modes=len(result))
        elif code is fp._ownership.__code__ and result is not None:
            # Generator yield; valid indexes the refinement, chosen indexes valid.
            parent = frame.f_back.f_locals
            site, mode, chosen, gains, _ = result
            for i, gain in zip(parent['valid'][chosen], gains, strict=True):
                trace['ownership'][parent['events'][i].event_id] = (site, mode, float(gain))
        elif code is fp._cross_origin.__code__:
            trace['cross'] = local['assignments'].copy()
        elif code is fp._duplicates.__code__:
            trace['duplicates'] = result

    observed = {f.__code__ for f in (fp._resolve_rivals, fp._cross_origin, fp._ownership,
                                    fp._templates, fp._modes, fp._duplicates)}

    def record(b, discoveries, units, coefficients, result, **options):
        trace['before'] = result.events
        prior = sys.getprofile()
        sys.setprofile(observe)
        try:
            return original(b, discoveries, units, coefficients, result, **options)
        finally:
            sys.setprofile(prior)

    wb.split_footprints = record
    try:
        fit = wb.production(block)
    finally:
        wb.split_footprints = original
    trace.setdefault('split', trace['rivals'])
    old.check([e.event_id for e in trace['before'] if e.event_id not in trace['duplicates']],
              [e.event_id for e in fit.refinement.events], 'duplicate replay')
    return fit, trace


def moves(fit):
    return {m['event']: m for d in getattr(fit, 'discoveries', ()) for audit in d.diagnostics
            for m in audit.get('reassigned', ()) if 'explained' in m}


def core(block, events, labels):
    """Re-evaluate individual events, never join entire trains or discard outliers.

    A replicated median can compete for the residual of its own anchor. Evaluate
    on the opposite time fold; ambiguous or incompatible calls keep a separate
    label. Fitted clocks and the full event multiset are invariant.
    """
    rate = block.clock.rate_hz
    radius = round(.00033*rate)
    t = np.array([clock(e)-block.start for e in events])
    valid = fp._supported(block, np.floor(t).astype(int), radius+1, radius+2)
    groups = defaultdict(list)
    for i in np.flatnonzero(valid):
        groups[labels[i]].append(i)
    result = labels.copy()
    anchors = Counter(name.split(':peak:')[0] for name in groups if ':peak:' in name)
    for name, ids in groups.items():
        # A consensus and its residual anchor are not two independent templates.
        if name in anchors or len(ids) < 18:
            continue
        anchor, _, suffix = name.partition(':peak:')
        if suffix:
            if anchor not in groups or anchors[anchor] != 1:
                continue
            ids = sorted(ids + groups[anchor])
        indices = np.asarray(ids)
        x = fp._windows(block, t[indices], radius).reshape(len(ids), -1)
        norm = np.linalg.norm(x, axis=1)
        if not norm.all():
            continue
        x /= norm[:, None]
        learn = np.array([labels[i] == name for i in ids])
        split = t[indices[learn][learn.sum()//2]]
        delta = t[indices]-split
        folds = [learn & (delta < -2*radius-4), learn & (delta >= 2*radius+4)]
        if min(a.sum() for a in folds) < 8:
            continue
        w = np.stack([np.median(x[a], axis=0) for a in folds])
        if old.cosine(*w) < .9:
            continue
        w /= np.linalg.norm(w, axis=1)[:, None]
        similarity = np.empty(len(ids))
        for wave, test in zip(w, (delta >= 0, delta < 0)):
            if suffix:
                # Require full-probe evidence to transfer across a peak boundary.
                similarity[test] = x[test] @ wave
            else:
                # Test local purity only where the training template has support.
                strength = np.linalg.norm(wave.reshape(2*radius+1, -1), axis=0)
                keep = np.tile(strength >= .25*strength.max(), 2*radius+1)
                # Profile the refinement's one-tick phase uncertainty in shape
                # space only. The output time is always the actual fitted time.
                times = t[indices[test]]
                similarity[test] = -1
                for shift in (-1, 0, 1):
                    local = fp._windows(block, times+shift, radius).reshape(len(times), -1)[:, keep]
                    scale = np.linalg.norm(local, axis=1)*np.linalg.norm(wave[keep])
                    cos = np.divide(local @ wave[keep], scale, out=np.zeros_like(scale), where=scale > 0)
                    similarity[test] = np.maximum(similarity[test], cos)
        # At least half the energy explained by a positive projection.
        weight = np.maximum(0, similarity)**2
        eligible = np.flatnonzero(weight >= .5)
        chosen = fp._compatible(t[indices], eligible, weight, .001*rate)
        if len(chosen) < 8 or 2*np.count_nonzero(learn[chosen]) < learn.sum():
            continue
        if suffix and np.count_nonzero(~learn[chosen]) < 8:
            continue
        for i in indices[learn]:
            result[i] = name + ':residual'
        for i in indices[chosen]:
            result[i] = name
    return result


def probes(block, fit):
    events = fit.refinement.events
    labels = [e.unit_id for e in events]
    changes = moves(fit)
    strict = labels.copy()
    for i, e in enumerate(events):
        m = changes.get(e.event_id)
        if m and m['explained'] < .5:
            strict[i] = m['previous']
    experimental = core(block, events, labels) if events and len(set(block.group_ids)) > 1 else labels
    out = {}
    for arm, names in zip(PROBES, (strict, experimental), strict=True):
        series = defaultdict(list)
        for event, name in zip(events, names, strict=True):
            series[name].append(clock(event))
        out[arm] = dict(series=dict(series), labels=names, changed=sum(a != b for a, b in zip(labels, names)))
    return out


def frozen(key, block, fit):
    predictions = {'production': old.trains(fit.refinement.events)}
    if key in PRIOR:
        row = old.load(V5 / 'opened' / f'{key}.json')
        predictions.update(row['trains'])
        old.check(row['asset_id'], MANIFEST[key]['asset_id'], key)
        old.check(row['voltage_sha256'], PRIOR[key]['voltage_sha256'], key)
    else:
        for arm in ARMS:
            paths = [V5 / 'sealed' / f'{key}-{arm}-{i}.json' for i in (1, 2)]
            data = paths[0].read_bytes()
            if paths[0].samefile(paths[1]) or data != paths[1].read_bytes():
                raise ValueError(f'{key}: {arm} replay mismatch')
            export = json.loads(data)
            row = export['input']
            old.check(export['candidate'], SOLVER, key)
            old.check(row['source_sha256'], MANIFEST[key]['source_sha256'], key)
            if arm == 'production':
                old.check(predictions[arm], export['trains'], key)
            else:
                predictions[arm] = export['trains']
    old.check(sha256(block.raw).hexdigest(), row['voltage_sha256'], key)
    old.check(row['xyz_sha256'], MANIFEST[key]['xyz_sha256'], key)
    return predictions


def geometry(xyz):
    distance = cdist(xyz, xyz)
    groups = []
    for start in range(0, len(xyz), 4):
        ids = np.arange(start, start+4)
        inside = distance[np.ix_(ids, ids)]
        outside = np.delete(distance[ids], ids, axis=1)
        # Ties are not interleaving. Also report the much weaker connectivity test.
        interleaved = outside.min(1) < inside.max(1)
        radius = np.sort(distance[ids], axis=1)[:, 1]
        adjacency = inside <= np.maximum.outer(radius, radius)
        groups.append(dict(diameter_um=inside.max(), closer_outside=int(interleaved.sum()),
                           connected=bool(np.linalg.matrix_power(adjacency, 3).all())))
    return dict(xyz_um=xyz.tolist(), quartets=groups,
                connected_quartets=sum(g['connected'] for g in groups),
                contacts_with_closer_outsider=sum(g['closer_outside'] for g in groups))


def allocation(ref, series):
    """Partition without double counting. Keep max-hit trains first where feasible."""
    row, _, strict, _ = old.score(ref, series)
    matches = old.match(ref, series, 3.)
    order = sorted(matches, key=lambda u: (-len(matches[u]), u))
    assigned = {}
    for unit in order:
        if not matches[unit] or len(assigned) == len(ref):
            break
        left = sorted(set(range(len(ref))) - assigned.keys())
        hits = old.assign(ref[left], series[unit], 3.)
        assigned.update({left[i]: (unit, j) for i, j in hits.items()})
    if len(assigned) != len(strict):
        # Overlapping windows can require an augmenting path.
        ordered = sorted((t, u, i) for u, times in series.items() for i, t in enumerate(times))
        assigned = {i: ordered[j][1:] for i, j in strict.items()}
    old.check(sum(u == row['mapping'] for u, _ in assigned.values()), row['tp'], 'mapped hits')
    return matches, order, assigned


def peak(wave):
    return int(np.abs(wave).max(axis=0).argmax())


def describe(block, xyz, fit, trace, ref, series, deep):
    matches, order, assigned = allocation(ref, series)
    primary = order[0]
    chosen = defaultdict(dict)
    for i, (name, j) in sorted(assigned.items()):
        chosen[name][j] = i
    names = [name for name in order if chosen[name]]
    events = defaultdict(list)
    for e in fit.refinement.events:
        events[e.unit_id].append(e)
    seeds = {e.event_id: e for e in fit.seeds}
    parents = {e.event_id: e for e in trace['before']}
    origins = old.origins(fit)
    initial = defaultdict(list)
    for d in fit.discoveries:
        for e in d.events:
            initial[e.unit_id].append(clock(e))
    for ticks in initial.values():
        ticks.sort()

    def path(e):
        uid = e.event_id
        parent = parents[uid]
        split, rivals, cross = (trace[s].get(uid, parent).unit_id for s in ('split', 'rivals', 'cross'))
        old.check(cross, e.unit_id, uid)
        stage = ('cross_origin' if cross != rivals else 'resolve_rivals' if rivals != split
                 else 'waveform_modes' if ':waveform:' in split else 'partition' if split != parent.unit_id
                 else 'unsplit')
        t = seeds[uid].sample_index
        ticks = initial[parent.unit_id]
        j = np.searchsorted(ticks, t-3)
        near = bool(j < len(ticks) and ticks[j] <= t+3)
        return [uid, origins[uid], parent.unit_id, near, split, rivals,
                trace['ownership'].get(uid), cross, stage]

    waves = old.mean_waves(block, {k: series[k] for k in names})
    rate = block.clock.rate_hz
    stats, counts, ledger, pairwise = {}, Counter(), [], []
    hit_groups = {origins[events[primary][j].event_id] for j in chosen[primary]}
    hit_parents = {parents[events[primary][j].event_id].unit_id for j in chosen[primary]}
    for name in names:
        train = events[name]
        ix = chosen[name]
        rows = [path(train[j]) for j in ix]
        stats[name] = dict(calls=len(train), individual_hits=len(matches[name]), exclusive_hits=len(ix),
                           per_10s=np.bincount([int(ref[i]//150000) for i in ix.values()], minlength=3).tolist(),
                           peak=peak(waves[name]), hit_quartets=Counter(r[1] for r in rows),
                           hit_parents=Counter(r[2] for r in rows), hit_stage=Counter(r[-1] for r in rows))
        if deep:
            stats[name].update(all_call_quartets=Counter(origins[e.event_id] for e in train),
                               before_cross=Counter(trace['rivals'].get(e.event_id, parents[e.event_id]).unit_id
                                                    for e in train))
        for (j, i), row in zip(ix.items(), rows, strict=True):
            if name != primary:
                counts['same_parent' if row[2] in hit_parents else 'same_quartet_other_parent'
                       if row[1] in hit_groups else 'other_quartet'] += 1
            if deep:
                ledger.append([i, float(ref[i]), clock(train[j]), *row])
    for left, right in combinations(names, 2):
        if left != primary and not deep:
            continue
        i, j = peak(waves[left]), peak(waves[right])
        pair = dict(left=left, right=right, peak_distance_um=float(np.linalg.norm(xyz[i]-xyz[j])),
                    different_peak_quartet=i//4 != j//4)
        if deep:
            pair.update(similarity=old.similarity(waves[left], waves[right], rate),
                        ccg=old.ccg(series[left], series[right], rate))
        pairwise.append(pair)
    peak_boundaries = sum(len(chosen[p['right']]) for p in pairwise
                          if p['left'] == primary and p['different_peak_quartet'])
    out = dict(primary=primary, fragments_by_origin=counts, trains=stats, pairs=pairwise,
               fragments_across_peak_quartets=peak_boundaries,
               uncovered=sorted(set(range(len(ref))) - assigned.keys()))
    if not deep:
        return out

    hit = chosen[primary]
    tp = np.array([t for j, t in enumerate(series[primary]) if j in hit])
    fp_indices = [j for j in range(len(events[primary])) if j not in hit]
    unmatched = np.asarray(series[primary])[fp_indices]
    sta = old.snippets(block, ref, 8).mean(0)
    tp_wave = old.snippets(block, tp, 8).mean(0)
    clips = old.snippets(block, unmatched, 8)
    fp_wave = clips.mean(0)
    fp_rows = []
    for j, t, clip in zip(fp_indices, unmatched, clips, strict=True):
        vs_tp = old.similarity(tp_wave, clip, rate)
        vs_sta = old.similarity(sta, clip, rate)
        fp_rows.append([float(t), *path(events[primary][j]), float(abs(tp-t).min()*1000/rate),
                        peak(clip), vs_tp['aligned'], vs_tp['norm_ratio'], vs_tp['lag'],
                        vs_sta['aligned'], vs_sta['norm_ratio'], vs_sta['lag']])
    out.update(covered=sorted(ledger), ownership_modes=trace['modes'], duplicates=trace['duplicates'],
               refined=len(parents), retained=len(fit.refinement.events), reference_peak=peak(sta),
               tp_peak=peak(tp_wave), unmatched_peak=peak(fp_wave),
               unmatched_vs_tp=old.similarity(tp_wave, fp_wave, rate),
               unmatched_vs_sta=old.similarity(sta, fp_wave, rate),
               unmatched_ccg_tp=old.ccg(tp, unmatched, rate),
               unmatched_sub_ms_to_tp=sum(r[10] < 1 for r in fp_rows),
               unmatched_sub_ms_isi=int((np.diff(unmatched) < rate*.001).sum()),
               train_sub_ms_isi=int((np.diff(series[primary]) < rate*.001).sum()),
               unmatched_stage=Counter(r[9] for r in fp_rows), unmatched_parents=Counter(r[3] for r in fp_rows),
               unmatched_near_discovery=sum(r[4] for r in fp_rows), unmatched=fp_rows,
               unmatched_quantiles={key: old.quantiles([r[i] for r in fp_rows])
                                    for i, key in enumerate(SIMILARITY, 12)})
    return out


PATH = ['event_id', 'quartet', 'discovery_parent', 'parent_discovery_within_3_ticks_of_seed',
        'after_partition_and_waveform_modes', 'after_resolve_rivals',
        'ownership_site_mode_gain_or_null', 'after_cross_origin', 'last_assignment']
SIMILARITY = ['tp_cosine', 'tp_norm_ratio', 'tp_lag', 'sta_cosine', 'sta_norm_ratio', 'sta_lag']


def score_opened(key, block, fit, alternatives, *, forensic=None):
    frozen_trains = frozen(key, block, fit)
    # First reference access. Neither fit nor probe takes labels, truth or cell metrics.
    ref = reference(key)
    expected = (PRIOR if key in PRIOR else RETIRED['sealed'])[key]['scores']
    scores = {a: metrics(ref, frozen_trains[a]) for a in ARMS}
    for arm in ARMS:
        for field in ('tp', 'mapped_events', 'reference', 'f1', 'sha256'):
            old.check(scores[arm][field], expected[arm][field], (key, arm, field))
    for arm, probe in alternatives.items():
        scores[arm] = metrics(ref, probe['series'])
        scores[arm]['changed_labels'] = probe['changed']
    snr = old.paired_v4.snr(block, {'1': ref})['1']
    best = max(F(scores[a]['f1']) for a in ARMS[1:])
    tier = best >= F(1, 2) or snr['peak_sd'] >= 8
    for arm in ('production', *alternatives):
        margin = F(scores[arm]['f1'])-best
        scores[arm].update(margin=str(margin), within_three=margin >= -F(3, 100),
                           catastrophe=best >= F(1, 2) and margin <= -F(1, 5))
    cell = dict(**snr, identifiable=tier, best=str(best), scores=scores, kiasort='PENDING_ISSUE')
    if forensic is not None:
        xyz, trace = forensic
        cell['geometry'] = geometry(xyz)
        cell['attribution'] = describe(block, xyz, fit, trace, ref, frozen_trains['production'],
                                       key in RETIRED['sealed'] or key == 'm139')
    return cell


def analyze(key):
    block, xyz = voltage(key)
    fit, trace = replay(block)
    return score_opened(key, block, fit, probes(block, fit), forensic=(xyz, trace))


def control(block, fit, ref, tags, run=probes):
    baseline = old.trains(fit.refinement.events)
    alternatives = run(block, fit)

    def evaluate(series):
        if tags is None:
            row = old.identity.hard(ref, series, 4.)
            return dict(mapping=row['mapping'], tp=row['tp'], fp=row['fp'], f1=row['micro_f1'])
        row = old.scores(ref, series, block.clock.rate_hz, tags)
        return dict(mapping=row['mapping'], tp=row['tp'], fp=row['mapped_events']-row['tp'],
                    f1=row['mapped_f1'], burst=row['by_type_recall'].get('burst'))

    before = evaluate(baseline)
    record = dict(production=before)
    for arm, candidate in alternatives.items():
        series = candidate['series']
        after = evaluate(series)
        # Refuse to infer safety from a Hungarian remap: do any originally
        # distinct mapped identities now contribute to the same output?
        mapped = {name: unit for unit, name in before['mapping'].items()}
        sources = defaultdict(set)
        for event, target in zip(fit.refinement.events, candidate['labels'], strict=True):
            if event.unit_id in mapped:
                sources[target].add(mapped[event.unit_id])
        mixed = {name: sorted(ids) for name, ids in sources.items() if len(ids) > 1}
        record[arm] = dict(**after, identical=baseline == series, mixed_sources=mixed,
                           changed=candidate['changed'], delta_fp=after['fp']-before['fp'])
    return record


def controls(run=probes):
    identity, hybrids, noise, ring = {}, {}, {}, {}

    def silence(key, block):
        fit = wb.production(block)
        noise[key] = dict(production=len(fit.refinement.events),
                          **{arm: sum(map(len, p['series'].values())) for arm, p in run(block, fit).items()})

    for key, block, wide in old.identity.cases():
        if not wide:
            seed, case = key.split(':')
            identity[key] = control(block, old.explicit.fit(block), old.identity.fixture(int(seed), case)[1], None, run)
            if case == 'noise':
                silence(key, block)
    for key, block, ref, tags in old.identity.injections():
        identity[key] = control(block, wb.sort_ring(block), ref, tags, run)
        hybrids[key] = control(block, wb.production(block), ref, tags, run)
    for seed in (730217, 730219):
        block, ref, tags = old.benchmark_ring.inject(old.benchmark_ring.dandi(), seed)
        ring[str(seed)] = control(block, wb.production(block), ref, tags, run)
    for name in ('common', 'white', 'transient'):
        for seed in (0, 80917):
            silence(f'{name}:{seed}', old.neighborhood_audit.fixture(name, seed)[0])
    old.check(tuple(map(len, (identity, hybrids, noise, ring))), (34, 8, 11, 2), 'controls')
    return dict(identity=identity, hybrids=hybrids, noise=noise, montague=ring)


def aggregate(cells, probe_names=PROBES):
    tier = [k for k, c in cells.items() if c['identifiable']]
    old.check((len(cells), len(tier)), (16, 11), 'panel')
    summary = {}
    for arm in (*ARMS, *probe_names):
        out = summary[arm] = {}
        for name, keys in [('all', cells), ('identifiable', tier)]:
            rows = [cells[k]['scores'][arm] for k in keys]
            n = sum(r['reference'] for r in rows)
            m = sum(r['mapped_events'] for r in rows)
            totals = out[name] = dict(reference=n, mapped_events=m)
            for timing in ('primary', 'same_mapping_05'):
                data = rows if timing == 'primary' else [r[timing] for r in rows]
                tp = sum(r['tp'] for r in data)
                totals[timing] = dict(tp=tp, pooled=str(F(2*tp, n+m)),
                                      mean=str(sum(F(r['f1']) for r in data)/len(keys)))
    def best(group, metric):
        return max(F(summary[a][group]['primary'][metric]) for a in ARMS[1:])
    floor = max(F(3, 4), best('identifiable', 'mean')+F(1, 20))
    for arm in ('production', *probe_names):
        close = [k for k in tier if cells[k]['scores'][arm]['within_three']]
        catastrophes = [k for k in cells if cells[k]['scores'][arm]['catastrophe']]
        pooled = all(F(summary[arm][g]['primary']['pooled']) > best(g, 'pooled') for g in ('all', 'identifiable'))
        mean = F(summary[arm]['identifiable']['primary']['mean'])
        summary[arm].update(within_three=close, catastrophes=catastrophes, mean_floor=str(floor),
                            mean_margin=str(mean-floor), both_pooled_pass=pooled,
                            opened_numeric_only=pooled and mean >= floor and 3*len(close) >= 2*len(tier)
                            and not catastrophes)
    return summary


def worker(key):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return controls() if key == 'controls' else analyze(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    old.paired_v3.verify_solver(SOLVER)
    old.check(set(MANIFEST), PRIOR.keys() | RETIRED['sealed'].keys(), 'manifest')
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(worker, ['controls', *MANIFEST]))
    cells = dict(zip(MANIFEST, rows[1:], strict=True))
    report = dict(solver=SOLVER, status='FROZEN', ship=False, kiasort='PENDING_ISSUE',
                  manifest_sha256=sha256(OPENED.read_bytes()).hexdigest(),
                  method=dict(
                      scoring='Fractions, 3 ticks; diagnostic 7.5 ticks on the same mapping. No shifts or unions.',
                      attribution='Assign disjoint hits in descending individual hits then name, falling back to maximum union if needed. Other quartet means outside ALL mapped TP origins. Descriptive, not proof of causal boundary effects. Exclusive counts need not equal individual matches.',
                      paths='Parent is the seed atom, not necessarily a P1 detection. Ownership is a signed one-based site, mode and held-out gain; not itself a move. Last assignment names the last label change, not the creation of a detection. Duplicates map rejected to surviving ID.',
                      geometry='Zero-based channels. Nearer outside than farthest inside; ties allowed. Connectivity via undirected nearest-neighbor edges including ties. Peak is largest absolute sample of mean full train waveform.',
                      waveforms='15 kHz, +/-8 ticks, interpolated voltage. Aligned cosine maximized over +/-4.5 ticks at half-tick steps. Lag samples right waveform later for positive lag. Ratio = right/left L2. CCG edges [-10,-1,1,10] ms; dip requires expected >=2 and center <=20% expected. Unmatched is relative to one patch, not proof of noise.',
                      strict_consensus='Return cross-origin moves explaining <1/2 energy to pre-cross labels; keep frozen duplicate decisions.',
                      predictive_core='Opposite-fold median voltage; require replicated direction >=0.9. Only one direct consensus may compete for anchor events; local purity split for unattached trains. Keep residuals. Multi-group only.',
                      limitations='Exploratory opened-data design, not an independent validation. No timing, detection or duplicate edits. Identity and hybrid single-group cases check parity, not cross-group safety. Mixed sources flag label mixing, not proof of a neuronal merge. No claim of full release-control or review parity.'),
                  covered_columns=['reference_index', 'reference_tick', 'event_tick', *PATH],
                  unmatched_columns=['event_tick', *PATH, 'nearest_tp_ms', 'peak', *SIMILARITY],
                  aggregate=aggregate(cells), controls=rows[0], cells=cells)
    json.dump(report, sys.stdout, allow_nan=False, default=old.scalar, indent=1)
    print()


if __name__ == '__main__':
    main()
