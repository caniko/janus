"""Post-score diagnostics only. Never change v3 predictions, clocks or matching rules."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.signal import find_peaks

from bio_diagnosis import snippets, triggered
from candidate_trace import cascade, source
from collision_audit import trains
from gensort.inference.transfer import _innovations, _select_seeds, integer_kernel, projection
from gensort.inference.wideband import production, spike_band
from gensort.objective import HISTORY
from paired_v3 import SEALS, committed, evaluate, recording, verify, verify_solver


SCORES = Path('verification/sealed_paired_v3.json')
RATE = 15000
STRICT, WIDE = 3., 7.5  # 0.2 ms primary, 0.5 ms diagnostic only


def voltage(root, key, arm):
    raw = np.load(root/f'{key}.npy', mmap_mode='r', allow_pickle=False)
    if sha256(raw).hexdigest() != arm['raw']:
        raise ValueError('changed acquisition')
    b = spike_band(source(raw, key, 30000., 1e6, 0.))
    if sha256(b.raw).hexdigest() != arm['voltage']:
        raise ValueError('changed spike band')
    return b


def proposal_trace(b, fit):
    """Measure each pre-selection gate separately, then reproduce the actual seed list."""
    y = b.voltage()
    y -= np.median(y, axis=0)
    y = _innovations(y, b, fit.noise)
    proposals = []
    gates = {k: {} for k in ('amplitude', 'snr', 'proposal')}
    # Post-fit spatial/waveform children also have templates, but never proposed seeds.
    original = {u.unit_id for r in fit.discoveries for u in r.units}
    for u, c in zip(fit.units, fit.coefficients, strict=True):
        if u.unit_id not in original:
            continue
        wave = integer_kernel(u, c)
        margin = len(wave)//2 + 2 + HISTORY
        padded = np.pad(wave, ((HISTORY, HISTORY), (0, 0)))
        op = fit.noise.condition(np.ones(padded.shape, bool))
        white = next(op.whiten(torch.from_numpy(padded))).numpy()
        kernel = np.pad(white, ((HISTORY, 0), (0, 0)))
        norm = np.linalg.norm(kernel)
        if norm == 0:
            continue
        kernel /= norm
        score = projection(y, kernel, 'reference')
        sigma = np.median(abs(score-np.median(score)))/.67448975
        # Peak separation runs after the height cut, as in transfer._score_proposals.
        for gate, height in (('amplitude', .25*norm), ('snr', 7*sigma), ('proposal', max(.25*norm, 7*sigma))):
            peaks, _ = find_peaks(score, height=height, distance=3)
            peaks = peaks[(peaks >= margin) & (peaks < len(y)-margin)]
            gates[gate][u.unit_id] = (peaks+b.start).tolist()
            if gate == 'proposal':
                proposals.extend((score[t], int(t), u, kernel, float(min(score[t]/norm, 4.))) for t in peaks)
    if trains(_select_seeds(b, proposals)) != trains(fit.seeds):
        raise ValueError('gate reconstruction did not reproduce m15 production seeds')
    return gates


def trace(root, arm):
    """Reconstruct the production cascade before any reference access."""
    verify_solver(arm['revision'])
    b = voltage(root, 'm15', arm)
    fit = production(b)
    stages = cascade(b, fit)['stages']
    if stages['final'] != arm['trains']:
        raise ValueError('production did not reproduce sealed events')
    stages.update(proposal_trace(b, fit))
    tested = {i for row in fit.refinement.trace for alt in row.get('alternatives', ()) for i in alt['ids']}
    winners = {e.event_id for e in fit.refinement.events}
    stages['kept_seed'] = trains(e for e in fit.seeds if e.event_id in winners)
    stages['rejected_tested'] = trains(e for e in fit.refinement.rejected if e.event_id in tested)
    return dict(revision=arm['revision'], voltage=arm['voltage'], stages=stages)


def reference(key, b):
    with recording(key, scoring=True) as (f, _):
        g = f['acquisition/ElectricalSeries']
        if (g['starting_time'][()] != 0 or g['starting_time'].attrs['rate'] != 2*RATE
                or 'timestamps' in g or f['timestamps_reference_time'][()] != f['session_start_time'][()]
                or list(f['units/id'][:]) != [1]):
            raise ValueError('unexpected v3 clock or cell')
        ticks = f['units/spike_times'][:] * RATE
        duration = len(g['data'])/(2*RATE)
    error = float(abs(2*ticks-np.rint(2*ticks)).max())
    if error > 1e-8 or not np.isfinite(ticks).all() or np.any(np.diff(ticks) <= 0):
        raise ValueError('off-grid reference')
    ref = ticks[(ticks >= b.start) & (ticks < b.stop)]
    # Non-overlapping windows make a nearest-event indicator one-to-one,
    # even after a common circular shift across the usable interval.
    gap = np.diff(np.r_[ref, ref[0]+len(b.raw)]).min()
    if gap <= 2*WIDE:
        raise ValueError('overlapping reference windows')
    return ref, dict(duration_s=duration, max_acquisition_grid_error_ticks=error,
                     first_s=float(ref[0]/RATE), last_s=float(ref[-1]/RATE),
                     reference_sha256=sha256(ref).hexdigest())


def distance(ref, times):
    x = np.r_[-np.inf, np.sort(times), np.inf]
    i = np.searchsorted(x, ref)
    return np.minimum(x[i]-ref, ref-x[i-1])


def pooled(ref, series):
    return distance(ref, [t for train in series.values() for t in train])


def shifted_trials(b, ref):
    offsets = np.arange(375, 3751)
    shifts = np.random.default_rng(413093).choice(np.r_[-offsets, offsets], 999, replace=False)
    trials = b.start + (ref-b.start + np.r_[0, shifts][:, None]) % len(b.raw)
    trials[0] = ref
    return trials


def chance(b, ref, trains_by_id, mapped):
    # Preserve synchrony between trains. Repeat the search over all trains
    # in each null draw rather than testing only the best-looking ones.
    trials = shifted_trials(b, ref)
    union = np.zeros(trials.shape, bool)
    maximum = np.zeros(len(trials)-1, int)
    hits = {}
    for k, train in trains_by_id.items():
        close = distance(trials, train) <= STRICT
        maximum = np.maximum(maximum, close[1:].sum(axis=1))
        union |= close
        if close[0].any():
            hits[k] = close[0]
    def rank(null, observed):
        return (1 + int((null >= observed).sum())) / (1 + len(null))
    count = union.sum(axis=1)
    supported = {}
    strong = np.zeros(len(ref), bool)
    for k, mask in hits.items():
        p = rank(maximum, mask.sum())
        if p <= .05:
            strong |= mask
            supported[k] = dict(events=len(trains_by_id[k]), hits=int(mask.sum()), max_train_p=p,
                                first_half=int(mask[ref < 15*RATE].sum()),
                                second_half=int(mask[ref >= 15*RATE].sum()),
                                outside_mapped=int((mask & ~hits[mapped]).sum()))
    multiplicity = np.sum(list(hits.values()), axis=0)
    return dict(matched=int(count[0]), trains_with_matches=len(hits),
                multi_train_references=int((multiplicity >= 2).sum()),
                null_mean=float(count[1:].mean()), null_p95=int(np.quantile(count[1:], .95, method='higher')),
                pooled_p=rank(count[1:], count[0]), supported=supported,
                supported_union=int(strong.sum()), supported_outside_mapped=int((strong & ~hits[mapped]).sum()))


def missed_context(b, times, stages, mapped):
    """Compare peak density and preceding mapped calls with shifted windows."""
    trials = shifted_trials(b, times)
    train = np.r_[-np.inf, stages['final'][mapped]]
    previous = train[np.searchsorted(train, trials-WIDE)-1]
    masks = {'prior_mapped_20ms': trials-previous <= .020*RATE}
    for k in ('amplitude', 'trigger', 'cluster'):
        masks[k] = pooled(trials, stages[k]) <= WIDE
    result = {}
    for k, mask in masks.items():
        counts = mask.sum(axis=1)
        result[k] = dict(observed=int(counts[0]), shift_mean=float(counts[1:].mean()),
                         shift_p95=int(np.quantile(counts[1:], .95, method='higher')))
    return result


def losses(b, ref, stages, arm_distances, trough, mapped):
    d = {k: pooled(ref, v) for k, v in stages.items() if k != 'final'}
    d.update(arm_distances)
    strict = {k: v <= STRICT for k, v in d.items()}
    wide = {k: v <= WIDE for k, v in d.items()}
    # A discovery trigger is not a prerequisite for a matched-filter seed.
    # Report the last available evidence; stage coverages need not be nested.
    reasons = [
        ('mapped', strict['mapped']), ('other_train', strict['final']),
        ('only_0.2_to_0.5_ms', wide['final']), ('fit_moved_out', wide['kept_seed']),
        ('rejected_tested', wide['rejected_tested']), ('rejected_untested', wide['matched']),
        ('deduplicated', wide['proposal']), ('cluster_no_proposal', wide['cluster']),
        ('trigger_only', wide['trigger'])]
    reason = np.select([mask for _, mask in reasons], [k for k, _ in reasons], default='no_trigger_or_proposal')
    def describe(mask):
        return dict(n=int(mask.sum()), lupin_any=int(strict['lupin'][mask].sum()),
                    lupin_mapped=int(strict['lupin_mapped'][mask].sum()),
                    median_trough_sd=float(np.median(trough[mask])))
    def coverage(mask):
        return dict(describe(mask), strict={k: int(v[mask].sum()) for k, v in strict.items()},
                    wide={k: int(v[mask].sum()) for k, v in wide.items()})
    # Gap after previous paired spike >20 ms starts a run; no labels enter inference.
    start = np.r_[True, np.diff(ref) > .020*RATE]
    index = np.arange(len(ref))
    ordinal = index - np.maximum.accumulate(index*start) + 1
    missing = ~wide['final'] & ~wide['proposal']
    return dict(partition={str(k): describe(reason == k) for k in np.unique(reason)},
                all=coverage(ordinal > 0), no_final_0_2ms=coverage(~strict['final']),
                no_final_0_5ms=coverage(~wide['final']),
                by_ordinal={str(j): coverage(ordinal == j) for j in np.unique(ordinal)},
                context_without_proposal=missed_context(b, ref[missing], stages, mapped),
                gate_overlap_without_proposal={
                    f'amplitude_{a}_snr_{s}': int((missing & (wide['amplitude'] == a) & (wide['snr'] == s)).sum())
                    for a in (0, 1) for s in (0, 1)},
                peaks={k: sum(map(len, stages[k].values())) for k in ('amplitude', 'snr', 'proposal', 'matched')})


def analyze(root, rows, seals, trace_path):
    scores = json.loads(committed(SCORES))
    if scores['seals_sha256'] != sha256(seals).hexdigest():
        raise ValueError('wrong score archive')
    payload = trace_path.read_bytes()
    replay = json.loads(payload)
    prod = rows['m15']['production']
    if (replay['revision'] != prod['revision'] or replay['voltage'] != prod['voltage']
            or replay['stages']['final'] != prod['trains']):
        raise ValueError('wrong trace')
    sessions = {}
    for key, arms in rows.items():
        b = voltage(root, key, arms['production'])
        ref, clock = reference(key, b)
        expected = scores['sealed'][key]['scores']
        if any(evaluate({'1': ref}, arm) != expected[k] for k, arm in arms.items()):
            raise ValueError('reference no longer reproduces v3 scores')
        scale = np.median(abs(b.raw), axis=0)/.67448975
        sta = triggered(b, ref, scale)
        wave = snippets(b, ref)
        # Choose the peak on the first 15 s, measure that same contact and lag on the last 15 s.
        first = ref < 15*RATE
        fit = wave[first].mean(axis=0)/scale
        i, j = np.unravel_index(abs(fit).argmax(), fit.shape)
        check = wave[~first].mean(axis=0)/scale
        sta['temporal_check'] = dict(channel=int(j), lag_ticks=int(i)-8, first_sd=float(fit[i, j]),
                                     second_sd=float(check[i, j]), second_peak_lag_ticks=int(abs(check[:, j]).argmax())-8)
        distances = {}
        coverage = {}
        for arm, name, union in [('production', 'mapped', 'final'), ('lupin', 'lupin_mapped', 'lupin')]:
            series = arms[arm]['trains']
            cell = expected[arm]['cells']['1']
            distances[name] = distance(ref, series[cell['mapping']])
            delta = distances[union] = pooled(ref, series)
            n = int((delta <= STRICT).sum())
            if (n != scores['posthoc']['results'][key][arm]['any_train_matches']
                    or (distances[name] <= STRICT).sum() != cell['tp']):
                raise ValueError('coverage differs from frozen matches')
            coverage[arm] = dict(mapped=cell['tp'], any_train=n, any_train_wide=int((delta <= WIDE).sum()))
        session = sessions[key] = dict(reference=len(ref), clock=clock, triggered=sta, coverage=coverage)
        mapped = expected['production']['cells']['1']['mapping']
        if key == 'm15':
            trough = -wave[:, :, j].min(axis=1)/scale[j]
            session['losses'] = losses(b, ref, replay['stages'], distances, trough, mapped)
        else:
            session['chance'] = chance(b, ref, arms['production']['trains'], mapped)
    return dict(solver=prod['revision'], seals_sha256=scores['seals_sha256'],
                trace_sha256=sha256(payload).hexdigest(), sessions=sessions)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(sys.argv[2])
    seals = committed(SEALS)
    frozen = json.loads(seals)
    manifest, rows = verify(root, frozen['candidate'])
    if manifest != frozen:
        raise ValueError('changed replay matrix')
    if sys.argv[1] == 'trace':
        result = trace(root, rows['m15']['production'])
    elif sys.argv[1] == 'score':
        result = analyze(root, rows, seals, Path(sys.argv[3]))
    else:
        raise SystemExit('trace ROOT | score ROOT TRACE')
    print(json.dumps(result, sort_keys=True, allow_nan=False))
