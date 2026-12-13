"""Post-replay agreement with previous proposals, not a paired accuracy evaluation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from candidate_trace import coverage_count
from long_mixing import ARMS, RATE


def agreement(a, b, frames):
    start = int(.01*RATE)
    if any(t != sorted(t) or (t and not start <= t[0] <= t[-1] < start+frames) for t in (a, b)):
        raise ValueError('unsorted or out-of-window proposals')
    shifted = sorted(start+(t-start+int(.1*RATE)) % frames for t in b)
    return [len(a), len(b), coverage_count(a, b, .0002*RATE), coverage_count(a, shifted, .0002*RATE)]


def comparisons(result, uid, previous, frames):
    j, m = result['joint'], result['marginal']
    def get(row, stage):
        return row[stage].get(uid, [])
    a, b = get(j, 'selected'), get(m, 'selected')
    row = dict(peaks=agreement(get(j, 'peaks'), get(m, 'peaks'), frames),
               fixed=agreement(a, b, frames), geometry=agreement(b, get(m, 'native'), frames))
    if previous is not None:
        row.update(joint_transport=agreement(a, previous, frames),
                   marginal_transport=agreement(b, previous, frames))
    return row


def transitions(sample):
    fates = Counter()
    tokens = []
    changed = 0
    for pair in sample['pairs']:
        tokens.append(pair['token'])
        changed += pair['joint'] != pair['marginal']
        for a, b in zip(pair['joint'], pair['marginal'], strict=True):
            fates[('keep' if a else 'drop')+'_'+('keep' if b else 'drop')] += 1
    return dict(population=sample['population'], sampled=len(tokens), changed_pairs=changed,
                token_sha256=sha256(''.join(tokens).encode()).hexdigest(), seed_fates=fates)


def compare(key, first, second):
    raw = Path(first).read_bytes()
    if raw != Path(second).read_bytes():
        raise ValueError('nonidentical whitening replays')
    forecasts = json.loads(raw)
    archive = json.loads(Path('verification/long_mixing.json').read_text())
    prior = archive['results'][key]
    if forecasts['key'] != key or forecasts['windows'] != [w['sha256'] for w in prior['windows']]:
        raise ValueError('voltage series or window mismatch')
    old = Path(f'runs/{key}-long-3.json').read_bytes()
    if sha256(old).hexdigest() != archive['replay_sha256'][key]['predictions'][0]:
        raise ValueError('quartet predictions changed')
    groups = json.loads(old)['groups']
    results = {}
    for arm in ARMS:
        rec = forecasts['arms'][arm]
        windows = rec.pop('held')
        units = rec['units']
        transport = {u: r['times'][0] for g in groups for u, r in g[arm].items() if 'times' in r}
        known = prior['arms'][arm]['trains']
        if set(units) != known.keys() or transport.keys() != {u for u in known if 'correspondence' in known[u]}:
            raise ValueError('cohort mismatch')
        rows = []
        for i, (window, meta) in enumerate(zip(windows, prior['windows'][1:], strict=True), 1):
            trains = {u: comparisons(window, u, transport[u][i] if u in transport else None, meta['frames'])
                      for u in units}
            rows.append(dict(start=meta['start'], trains=trains,
                             voltage={k: v['voltage'] for k, v in window.items()},
                             fixed_pairs={k: transitions(v['refinement']) for k, v in window.items()}))
        results[arm] = dict(**rec, previously_mapped=prior['arms'][arm]['previously_mapped'], held=rows)
    return dict(key=key, sha256=sha256(raw).hexdigest(), windows=forecasts['windows'], arms=results)


if __name__ == '__main__':
    print(json.dumps(compare(*sys.argv[1:]), allow_nan=False, sort_keys=True))
