"""Correspondence after byte-identical voltage replays, never an input to detection."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

from candidate_trace import coverage_count
from long_mixing import ARMS, RATE


def agreement(a, b):
    n = coverage_count(a, b, .0002*RATE)
    union = len(a)+len(b)-n
    return dict(counts=[len(a), len(b)], matches=n, jaccard=n/union if union else None)


def link(original, times):
    full, early, late = times
    # Compare each training half against a template from the opposite half.
    # The original full-probe train is an anchor, not biological truth.
    mid = 15*RATE
    cross = [agreement([t for t in original if (t < mid) == left],
                       [t for t in bank[0] if (t < mid) == left])
             for left, bank in [(True, late), (False, early)]]
    held = [[agreement(a[i], b[i]) for a, b in combinations((full, early, late), 2)] for i in (1, 2)]
    stable = all(row['matches'] >= 8 and row['jaccard'] >= .5 for row in cross+held[0]+held[1])
    return dict(cross=cross, held=held, stable=stable, times_sha256=sha256(json.dumps(times).encode()).hexdigest())


def summarize(key, first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('replays differ')
    result = json.loads(data)
    expected = [(i*30+.01, 449700) for i in range(3)]
    if result['key'] != key or [(w['start'], w['frames']) for w in result['windows']] != expected:
        raise ValueError('wrong recording or analysis intervals')
    original = Path(f'runs/{key}-range-1.json').read_bytes()
    archived = json.loads(Path('verification/paired_range_result.json').read_text())['measurement'][key]
    if sha256(original).hexdigest() != archived['seal']:
        raise ValueError('original train seal mismatch')
    trace = json.loads(original)['trace']
    results = {}
    for arm in ARMS:
        trains = trace[arm]['stages']['final']
        records = {u: r for group in result['groups'] for u, r in group[arm].items()}
        if trains.keys() != records.keys():
            raise ValueError('missing or unexpected trains')
        for uid, row in records.items():
            if 'times' not in row:
                continue
            times = row.pop('times')
            if list(map(len, times[0])) != row['base']['events']:
                raise ValueError('forecast support mismatch')
            row.update(link(trains[uid], times))
        uid, = archived[arm]['scores']['mapping'].values()
        results[arm] = dict(previously_mapped=uid, trains=records)
    return dict(replay_sha256=sha256(data).hexdigest(), original_sha256=archived['seal'],
                windows=result['windows'], arms=results)


if __name__ == '__main__':
    print(json.dumps(summarize(*sys.argv[1:]), allow_nan=False))
