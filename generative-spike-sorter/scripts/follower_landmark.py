"""Opened m15 diagnostic: measure first, replay byte-for-byte, then read paired times."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


PROTOCOL = Path('verification/follower_landmark_protocol.json')
# The pinned spike-band clock is 15 kHz. All coordinates below are in ticks.
RADIUS, RETURN = 3, 6


def _pairs(train, start):
    gap = np.diff(train)
    lead = np.flatnonzero((gap >= 30) & (gap <= 150) & (np.diff(train, prepend=start)[:-1] > 300))
    return lead[:, None] + [0, 1]


def _projection(x, pairs):
    # x and both members of every training pair are local to the opposite half.
    leaders = np.rint(pairs[:, 0]).astype(int)
    if len(leaders) < 8:
        return None
    scale = np.median(abs(x), axis=0)/.67448975
    if np.any(scale <= 0):
        return None
    wave = np.median(x[leaders[:, None]+np.arange(-RADIUS, RADIUS+1)], axis=0)/scale
    strongest = wave[np.max(abs(wave), axis=1).argmax()]
    core = np.argsort(-abs(strongest), kind='stable')[:4]
    norm = np.linalg.norm(strongest[core])
    if not norm:
        return None
    return core, strongest[core]/norm, scale[core], len(leaders)


def _mark(signal, center):
    """Integer crest and first descending half-height crossing, or missing support."""
    if center-RADIUS-1 < 0 or center+RADIUS+RETURN >= len(signal):
        return None, None
    candidates = [i for i in range(center-RADIUS, center+RADIUS+1)
                  if signal[i] > 0 and signal[i-1] < signal[i] >= signal[i+1]]
    if not candidates:
        return None, None
    peak = max(candidates, key=signal.__getitem__)
    height = signal[peak]/2
    for i in range(peak, peak+RETURN):
        if signal[i+1] <= height:
            return peak, i+(signal[i]-height)/(signal[i]-signal[i+1])
    return peak, None


def _measure(x, start, train, added):
    mid = start+len(x)//2
    pairs = _pairs(train, start)
    times = train[pairs]
    lag = added[:, None]-times[:, 1]
    links = [pairs[mask].tolist() for mask in (lag >= 30-RADIUS-2) & (lag <= 300+RADIUS+2)]
    crest, crossing = added.copy(), added.copy()
    supported = np.zeros(len(added), bool)
    folds = []
    for lo, hi, a, b in ((start, mid, mid, start+len(x)), (mid, start+len(x), start, mid)):
        training = times[(times[:, 0]-a > 300) & (times[:, 1] < b)]
        projection = _projection(x[a-start:b-start], training-a)
        if projection is None:
            folds.append(None)
            continue
        core, weights, scale, n = projection
        signal = x[lo-start:hi-start, core] @ (weights/scale)
        folds.append(dict(training_pairs=n, channels=core.tolist(), weights=weights.tolist(), scale=scale.tolist()))
        for j in np.flatnonzero((added >= lo) & (added < hi)):
            peak, half = _mark(signal, round(added[j])-lo)
            if peak is not None:
                crest[j] = lo+peak
            if half is not None:
                crossing[j] = lo+half
                supported[j] = True
    return dict(folds=folds, links=links, supported=supported.tolist(), crest=crest.tolist(),
                half_height=crossing.tolist(), frozen=added.tolist(), second_half=(added >= mid).tolist())


def _permutations(added, crossing, second, supported):
    rng = np.random.default_rng(413093)
    trials = np.tile(added, (999, 1))
    for fold in (False, True):
        mask = supported & (second == fold)
        offsets = crossing[mask]-added[mask]
        trials[:, mask] += rng.permuted(np.broadcast_to(offsets, (len(trials), len(offsets))), axis=1)
    return trials


def _ordering(links, strict, outside, eligible):
    """Count each uniquely linked doublet once, even with multiple followers."""
    groups = {}
    for i in np.flatnonzero(eligible):
        if len(links[i]) == 1:
            groups.setdefault(tuple(links[i][0]), []).append(i)
    earlier = later = mixed = 0
    for indices in groups.values():
        # Indices have the order of the frozen calls, not the new timestamps.
        hit = [i for i in indices if strict[i]]
        miss = [i for i in indices if outside[i]]
        if hit and miss:
            if miss[-1] < hit[0]:
                earlier += 1
            elif hit[-1] < miss[0]:
                later += 1
            else:
                mixed += 1
    return dict(doublets=len(groups), outside_first=earlier, outside_last=later, interleaved=mixed)


def _context(ref, train, added, links, arms, second):
    from candidate_trace import coverage_count
    from gensort.evaluation import _match_times
    from paired_recall import RATE, STRICT, WIDE, distance

    matched = []
    for tol in (STRICT, WIDE):
        matched.append({j for _, j in _match_times(ref, train, tol)})
    near = distance(added, ref)
    masks = dict(strict=near <= STRICT, near_miss=(near > STRICT) & (near <= WIDE), outside=near > WIDE)
    other, units = {}, {}
    for name in ('lupin', 'mountainsort5'):
        units[name] = {}
        other[name] = np.zeros(len(added), bool)
        for key, times in arms[name]['trains'].items():
            close = distance(added, times) <= STRICT
            if close.any():
                other[name] |= close
                units[name][key] = dict(events=len(times), paired_hits=coverage_count(ref, times, STRICT),
                                        coincidences={k: int(close[v].sum()) for k, v in masks.items()})
    result, lags = {}, {}
    for label, mask in masks.items():
        groups = [links[i] for i in np.flatnonzero(mask)]
        unique = [tuple(group[0]) for group in groups if len(group) == 1]
        delays = [t-train[g[0][1]] for t, g in zip(added[mask], groups, strict=True) if len(g) == 1]
        lags[label] = (np.quantile(delays, [.25, .5, .75])*1000/RATE).tolist() if delays else None
        def histogram(hits):
            counts = Counter(len(hits.intersection(pair)) for pair in unique)
            return dict(neither=counts[0], one=counts[1], both=counts[2])
        result[label] = dict(calls=len(groups), unlinked=groups.count([]), ambiguous=sum(len(g)>1 for g in groups),
                             distinct_doublets=len(set(unique)), parents_200us=histogram(matched[0]),
                             parents_500us=histogram(matched[1]),
                             other_sorter={k: int(v[mask].sum()) for k, v in other.items()})
    order = {k: _ordering(links, masks['strict'], masks['outside'], v)
             for k, v in [('all', np.ones(len(added), bool)), ('first', ~second), ('second', second)]}
    return result, dict(coinciding_units=units, lag_from_second_parent_ms=lags, order=order)


def _score(block, train, marks, arms, prior):
    from follower_trial import shifts, summary
    from gensort.evaluation import _match_times
    from paired_recall import STRICT, WIDE, distance, reference

    ref, clock = reference('m15', block)
    if clock['reference_sha256'] != prior['m15_intersection']['reference_sha256']:
        raise ValueError('changed paired reference')
    rate = block.clock.rate_hz
    original, crest, half, second, supported = (np.asarray(marks[k]) for k in
                                              ('frozen', 'crest', 'half_height', 'second_half', 'supported'))
    # Every permuted call must still have a disjoint match window, including
    # with respect to the unchanged train. Reference spacing is checked on load.
    bound = max(np.max(abs(half-original)), np.max(abs(crest-original)))
    if (np.min(np.diff(original)) <= 2*(bound+STRICT) or distance(original, train).min() <= bound+2*STRICT):
        raise ValueError('permuted windows may compete for a reference')
    old = distance(original, ref)
    results, matched = {}, {}
    for name, calls in [('frozen', original), ('crest', crest), ('half_height', half)]:
        all_calls = np.r_[train, calls]
        matches = _match_times(ref, all_calls, STRICT)
        hits = np.zeros(len(all_calls), bool)
        for _, j in matches:
            hits[j] = True
        added_hits = matched[name] = hits[len(train):]
        delta = [abs(ref[i]-all_calls[j]) for i, j in matches]
        n = len(matches)
        def changes(mask):
            return dict(calls=int(mask.sum()), hits=int(added_hits[mask].sum()),
                        gained=int((mask & added_hits & (old > STRICT)).sum()),
                        lost=int((mask & ~added_hits & (old <= STRICT)).sum()))
        results[name] = dict(tp=n, mapped_events=len(all_calls), mapped_precision=n/len(all_calls),
                             recall=n/len(ref), mapped_f1=2*n/(len(ref)+len(all_calls)),
                             median_us=float(np.median(delta))*1e6/rate, additions=changes(np.ones(len(calls), bool)),
                             by_half=[changes(~second), changes(second)],
                             with_landmark=changes(supported), without_landmark=changes(~supported),
                             from_near=changes((old > STRICT) & (old <= WIDE)), from_outside=changes(old > WIDE))
    previous = prior['opened']['m15']['candidate']
    if any(results['frozen'][k] != v for k, v in previous.items() if k not in ('mapping', 'fn')):
        raise ValueError('frozen trial not reproduced')
    trials = _permutations(original, half, second, supported)
    counts = (distance(trials, ref) <= STRICT).sum(axis=1)
    primary = matched['half_height']
    null = summary(np.r_[primary.sum(), counts])
    shifted = block.start + (ref-block.start + shifts(rate)[:, None]) % len(block.raw)
    shifted[0] = ref
    locking = summary((distance(shifted, half) <= STRICT).sum(axis=1))
    gates = dict(preserve_precision=int(primary.sum()) >= 26,
                 no_half_loss=all(primary[m].sum() >= matched['frozen'][m].sum() for m in (~second, second)),
                 specific=null['observed'] > null['p99'])
    context, exploratory = _context(ref, train, original, marks['links'], arms, second)
    return dict(reference=len(ref), supported=int(supported.sum()), scores=results,
                displacement_us=np.quantile((half-original)*1e6/rate, [.25, .5, .75]).tolist(),
                permutations=null, circular_shifts=locking, gates=gates,
                parent_context=context, posthoc=exploratory)


def main(root, folder, replay=None):
    from paired_recall import voltage
    from paired_v3 import SEALS, committed, verify

    plan = json.loads(committed(PROTOCOL))
    m15 = (folder/'m15.json').read_bytes()
    for key, digest in plan['prediction_file_sha256'].items():
        data = m15 if key == 'm15' else (folder/f'{key}.json').read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'wrong frozen predictions for {key}')
    row = json.loads(m15)
    seals = json.loads(committed(SEALS))
    manifest, rows = verify(root, seals['candidate'])
    arms = rows['m15']
    if manifest != seals or row['baseline'] != arms['production']['trains']:
        raise ValueError('changed v3 replay matrix')
    block = voltage(root, 'm15', arms['production'])
    (unit, times), = row['additions'].items()
    train = np.asarray(row['baseline'][unit], dtype=float)
    x = block.voltage()
    x -= np.median(x, axis=1, keepdims=True)
    marks = _measure(x, block.start, train, np.asarray(times, dtype=float))
    del x
    if 'gensort.evaluation' in sys.modules or sha256(block.raw).hexdigest() != row['voltage']:
        raise ValueError('evaluator import or voltage change during measurement')
    payload = json.dumps(marks, sort_keys=True, allow_nan=False)+'\n'
    if replay is None:
        sys.stdout.write(payload)
        return
    if replay.read_bytes() != payload.encode():
        raise ValueError('landmark replay mismatch')
    raw = committed(PROTOCOL.with_name(plan['source']))
    prior = json.loads(raw)
    if sha256(raw).hexdigest() != plan['source_sha256'] or prior['opened']['m15']['candidate']['mapping'] != {'1': unit}:
        raise ValueError('wrong frozen score or assignment')
    result = _score(block, train, marks, arms, prior)
    result.update(measurement_sha256=sha256(payload.encode()).hexdigest(), unit=unit, folds=marks['folds'])
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        raise SystemExit('follower_landmark.py ROOT FOLDER [FIRST_MEASUREMENT]')
    main(*map(Path, sys.argv[1:]))
