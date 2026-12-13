"""Post-replay attribution. Reads archived predictions, not biological spike times."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from candidate_trace import coverage_count
from long_mixing import ARMS, RATE


STEPS = ('cross', 'transport', 'original', 'complete', 'marginal', 'joint_core', 'within',
         'matched', 'retained', 'final')


def compare(a, b):
    # The archived split-half diagnostic matched each half separately.
    mid = 15*RATE
    hits = 0
    for left in (True, False):
        x = [t for t in a if (t < mid) == left]
        y = [t for t in b if (t < mid) == left]
        hits += coverage_count(x, y, .0002*RATE)
    return hits


def measure(paths, rejected):
    final = paths['final']
    shifted = sorted(150+(t-150+.1*RATE) % (30*RATE-300) for t in final)
    rows = {}
    prior = None
    for name in STEPS:
        t = paths[name]
        if any(a > b for a, b in zip(t, t[1:])):
            raise ValueError('unsorted timestamps')
        rows[name] = [len(t), compare(t, final), compare(t, shifted),
                      None if prior is None else compare(t, prior)]
        prior = t
    # Maximum one-to-one matches to each fate can overlap. Bound the number
    # paired to a rejected seed rather than assigning ambiguous pairs twice.
    bounds = {}
    for name in ('cross', 'transport'):
        q = paths[name]
        hits = compare(q, paths['matched'])
        bounds[name] = dict(no_seed=len(q)-hits, paired=hits,
                            rejected_min=hits-compare(q, paths['retained']), rejected_max=compare(q, rejected))
    return dict(stages=rows, attribution=bounds)


def summary(key, first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('fresh replays disagree')
    forecast = json.loads(data)
    prior = json.loads(Path('verification/long_mixing.json').read_text())
    hashes = prior['replay_sha256'][key]
    def sealed(path, digest):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError('archive digest mismatch')
        return json.loads(raw)
    reference = sealed(f'runs/{key}-range-1.json', hashes['original'])['trace']
    quartets = sealed(f'runs/{key}-long-3.json', hashes['predictions'][0])['groups']
    result = {}
    for arm in ARMS:
        stages = reference[arm]['stages']
        archived = prior['results'][key]['arms'][arm]
        run = forecast[arm]
        series = run.pop('series')
        records = {u: r for g in quartets for u, r in g[arm].items()}
        if records.keys() != stages['final'].keys() or run['matched'] != sum(map(len, stages['matched'].values())):
            raise ValueError('unexpected full-probe cohort')
        reports = {}
        for uid, record in records.items():
            if 'times' not in record:
                continue
            full, early, late = record['times']
            paths = {name: values.get(uid, []) for name, values in series.items()}
            if full[0] != paths['transport']:
                raise ValueError('quartet replay changed')
            paths['cross'] = [t for t in late[0] if t < 15*RATE]+[t for t in early[0] if t >= 15*RATE]
            paths['matched'] = stages['matched'][uid]
            rejected = set(stages['rejected'].get(uid, ()))
            paths['retained'] = [t for t in paths['matched'] if t not in rejected]
            paths['final'] = stages['final'][uid]
            reports[uid] = measure(paths, sorted(rejected))
            old = archived['trains'][uid]['correspondence'][:2]
            if reports[uid]['stages']['cross'][1] != sum(x[2] for x in old):
                raise ValueError('split-half anchor count changed')
        result[arm] = dict(**run, previously_mapped=archived['previously_mapped'], trains=reports,
                           excluded=sorted(records.keys()-reports.keys()))
    return dict(sha256=sha256(data).hexdigest(), arms=result)


if __name__ == '__main__':
    print(json.dumps(summary(*sys.argv[1:]), allow_nan=False, sort_keys=True))
