"""Stage unlabeled voltage and score two sealed interval-reference replays."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from pickup_controls import CORRELATIONS, pilots
from transient_controls import checked_measure
from union_controls import cases
from witness_controls import conditions


SEEDS = (2261213, 2292227, 2323241, 2354257, 2385271)


def aliases(trials, guards):
    signals = {case: (x, ref) for case, x, ref in trials}
    background, _ = signals['noise']
    pair, ref = signals['gap_0']
    pulse = (pair-background)[:, ::4]
    # Two interpretations of the same voltage, not two independent draws:
    # gain 1.5 without spikes or gain 0.5 plus one pulse on each active site.
    mix = pulse.repeat(4, axis=1)
    mix[:, ::4] = 1.5*pulse
    np.testing.assert_array_equal(mix[:, ::4], .5*pulse + pulse)
    x = np.concatenate((guards[:2], background+mix, guards[2:]))
    yield 'alias_only', x, {}
    yield 'alias_pair', x, ref
    for case, silent in [('held_missing', [1, 5]), ('proxy_missing', [2, 3, 6, 7])]:
        partial = x.copy()
        partial[2:-2, silent] = background[:, silent]
        yield case, partial, {}


def matrix():
    for i, seed in enumerate(SEEDS):
        for rho in CORRELATIONS:
            train, cov, trials = cases(seed, rho)
            rng = np.random.default_rng([seed, 1])
            guards = rng.normal(size=(4, 8)) @ np.linalg.cholesky(cov).T
            unequal = [(rng.uniform(.65, .9), 1), (rng.uniform(1.1, 1.35), -1)]
            if i % 2:
                unequal.reverse()
            for regime, initial in [('flat', [(1., 0), (1., 0)]), ('unequal', unequal)]:
                drive, fit = pilots(rng, cov, initial)
                records = [(name, x, ref) for _, name, x, ref, *_ in conditions(seed, trials, initial, guards)]
                records.extend(aliases(trials, guards))
                yield seed, rho, regime, train, cov, drive, fit, records


def stage(target):
    arrays = dict(calibration=[], covariance=[], drive=[], initial=[], voltage=[])
    for session in matrix():
        for name, value in zip(('calibration', 'covariance', 'drive', 'initial'), session[3:-1], strict=True):
            arrays[name].append(value)
        arrays['voltage'].append([x for _, x, _ in session[-1]])
    with Path(target).open('xb') as f:
        np.savez(f, **arrays)


def measure(ref, events):
    m = checked_measure(ref, events)
    return [m[k] for k in ('tp', 'fp', 'fn', 'hungarian_tp', 'median_us')]


def score(first, second):
    data = Path(first).read_bytes()
    if data != Path(second).read_bytes():
        raise ValueError('predictions differ between processes')
    rows = []
    for session, forecasts in zip(matrix(), json.loads(data), strict=True):
        seed, rho, regime, *_, trials = session
        by_case = {trial[0]: row for trial, row in zip(trials, forecasts, strict=True)}
        if by_case['alias_pair'] != by_case['alias_only']:
            raise ValueError('different decisions on identical observations')
        original = by_case['alias_only']['arms']
        for variant in ('held_missing', 'proxy_missing'):
            if by_case[variant]['arms']['raw'] != original['raw']:
                raise ValueError('reference voltage changed the raw fit')
        if by_case['held_missing']['arms']['always'] != original['always']:
            raise ValueError('held contact affected the artifact-only screen')
        for (case, x, ref), row in zip(trials, forecasts, strict=True):
            if row['voltage'] != sha256(x).hexdigest():
                raise ValueError('wrong recording')
            arms = row['arms']
            raw = arms['raw']['final']
            for name in ('none', 'always', 'local'):
                partition = arms[name]['final'] + arms[name]['unresolved']
                if sorted(partition) != sorted(raw):
                    raise ValueError('unaccounted raw event')
            metrics = {name: measure(ref, fit['final']) for name, fit in arms.items()}
            unresolved = {name: measure(ref, fit['unresolved'])[:2] for name, fit in arms.items()
                          if 'unresolved' in fit}
            search = {name: {k: arms[name][k] for k in ('truncated', 'components', 'search')}
                      for name in ('joint', 'raw')}
            rows.append(dict(seed=seed, rho=rho, regime=regime, case=case, metrics=metrics,
                             seeds=measure(ref, arms['raw']['seeds']), unresolved=unresolved,
                             budget=row['budget'], search=search))
    return dict(forecast_sha256=sha256(data).hexdigest(), rows=rows)


def summarize(rows):
    def total(arm):
        tp, fp, fn = (sum(r['metrics'][arm][i] for r in rows) for i in range(3))
        return [tp, fp, fn, tp/(tp+fp) if tp+fp else None, tp/(tp+fn) if tp+fn else None,
                2*tp/(2*tp+fp+fn) if tp+fp+fn else None]

    return {arm: total(arm) for arm in rows[0]['metrics']}


def aggregate(scored, protocol):
    raw = json.loads(Path(scored).read_bytes())
    spec = json.loads(Path(protocol).read_bytes())
    strata = defaultdict(list)
    cases = defaultdict(list)
    search = defaultdict(Counter)
    budget = Counter()
    hungarian = Counter()
    for row in raw['rows']:
        strata[row['regime'], row['rho'], row['case']].append(row)
        cases[row['case']].append(row)
        budget.update(row['budget'])
        for arm, counts in row['search'].items():
            search[arm].update(counts['search'])
            search[arm].update(components=counts['components'], truncated=counts['truncated'])
        for arm, m in row['metrics'].items():
            if m[0] != m[3]:
                hungarian[arm] += 1
    groups = spec['groups']
    expected = {(g, r, c) for g in spec['regimes'] for r in spec['correlations']
                for names in groups.values() for c in names}
    if strata.keys() != expected or any([r['seed'] for r in cell] != spec['seeds'] for cell in strata.values()):
        raise ValueError('missing or duplicated conditions')
    sections, cells = {}, []
    for group, names in groups.items():
        subset = [row for c in names for row in cases[c]]
        failures = {'joint': [], 'stable': []}
        for (g, r, c), cell in strata.items():
            if c not in names:
                continue
            result = summarize(cell)
            local = result['local']
            for arm, vetoes in failures.items():
                base = result[arm]
                for i, key in [(1, 'FP'), (2, 'FN')]:
                    if local[i] > base[i]:
                        vetoes.append([g, r, c, key, local[i]-base[i]])
                if arm == 'joint' and c == 'gap_0' and r == .85:
                    if local[5] is None or base[5] is None or local[5] <= base[5]:
                        vetoes.append([g, r, c, 'F1', [local[5], base[5]]])
            cells.append(dict(regime=g, rho=r, case=c, outcomes=result,
                              by_seed=[[row['metrics'][a][:3] for a in spec['arms']] for row in cell],
                              local_median_us=[row['metrics']['local'][4] for row in cell]))
        withheld = {a: [sum(r['unresolved'][a][i] for r in subset) for i in range(2)]
                    for a in subset[0]['unresolved']}
        sections[group] = dict(clips=len(subset), outcomes=summarize(subset), vetoes=failures,
                               unresolved=withheld)
    primary = sections['primary']['outcomes']
    fewer_misses = primary['local'][2] < primary['stable'][2]
    no_regression = not any(v for s in sections.values() for v in s['vetoes'].values())
    silent_alias = not any(r['metrics']['local'][0]+r['metrics']['local'][1] for r in cases['alias_pair'])
    return dict(forecast_sha256=raw['forecast_sha256'], sections=sections, strata=cells,
                by_case={c: summarize(rows) for c, rows in cases.items()}, search=search, budget=budget,
                hungarian_count_differences=hungarian, fewer_primary_misses=fewer_misses,
                no_alias_calls=silent_alias, passed=fewer_misses and no_regression and silent_alias)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] in ('score', 'aggregate'):
        fn = score if sys.argv[1] == 'score' else aggregate
        print(json.dumps(fn(*sys.argv[2:]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage target.npz | score first.json second.json | aggregate scores.json protocol.json')
