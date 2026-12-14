"""Simulate a second measurement path; score only after both blind replays agree."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from interval_controls import aliases, measure, summarize
from pickup_controls import CORRELATIONS, pilots, shifted
from union_controls import cases
from witness_controls import conditions


SEEDS = (2416289, 2447303, 2478319, 2509333, 2540351)


def analog_paths(seed, trials, initial, guards):
    """Drive the monitor from the simulated disturbance, never the active residual."""
    v = {case: x for case, x, _ in trials}
    background = v['noise']
    pair = (v['gap_0'] - background)[:, ::4]
    common = (v['common'] - background)[:, ::4]
    ringing = (v['ringing'] - background)[:, ::4]
    shared = pair[:, :1].repeat(2, axis=1)
    delayed = common.copy()
    delayed[:, 1] = shifted(common[:, 1], 1)
    pulses = dict(common=common, ringing=ringing, shared_spike_shape=shared,
                  sync_plus_common=common, weak_plus_ringing=ringing, sync_minus_shared=-shared,
                  gain_skew=common*[.8, 1.2], group_delay=delayed, drift_only=ringing,
                  drift_with_pair=ringing, revert_only=ringing, revert_with_pair=ringing,
                  late_only=ringing, late_with_pair=ringing)
    support = np.convolve((ringing[:, 0] != 0).astype(int), np.ones(5, int), 'same') > 0
    drive = np.random.default_rng([seed, 5]).normal(size=(len(pair)+4, 2))
    t = np.arange(len(pair))+2
    for _, name, x, ref, _, response, _ in conditions(seed, trials, initial, guards):
        kind = name.removeprefix('after_').removeprefix('driven_').removeprefix('hidden_')
        pickup = np.zeros_like(pair)
        for i, (g, d) in enumerate(response):
            if kind in pulses:
                pickup[:, i] = g*shifted(pulses[kind][:, i], d)
            if name.startswith(('driven_', 'hidden_')):
                signal = g*drive[t-d, i]
                if name.startswith('hidden_'):
                    gain, lag = initial[i]
                    signal = np.where(support, signal, gain*drive[t-lag, i])
                pickup[:, i] += signal
        # Generator check only: confirm every monitored pulse against its
        # clean counterpart. No clean signal or metadata is staged for fitting.
        source = {'sync_plus_common': 'gap_0', 'weak_plus_ringing': 'weak_sync',
                  'sync_minus_shared': 'gap_0', 'drift_with_pair': 'gap_0',
                  'late_with_pair': 'gap_0', 'revert_with_pair': 'gap_0'}.get(kind, kind)
        if source in pulses or source.startswith('off_support'):
            source = 'noise'
        np.testing.assert_allclose(x[2:-2, ::4], v[source][:, ::4]+pickup, rtol=0, atol=1e-12)
        yield name, x, ref, pickup
    alias = list(aliases(trials, guards))
    for name, x, ref in alias:
        yield name, x, ref, (.5 if name == 'alias_pair' else 1.5)*pair
    # Same active voltages and electronics noise. Stress one assumption at a time.
    for fault in ('upstream', 'gain', 'lag', 'leak'):
        for name, x, ref in alias[:2]:
            pickup = (.5 if name == 'alias_pair' else 1.5)*pair
            if fault == 'upstream':
                pickup = pair
            elif fault == 'gain':
                pickup *= .8
            elif fault == 'lag':
                pickup = shifted(pickup, 1)
            elif name == 'alias_pair':
                pickup += .5*pair
            yield fault+'_'+name, x, ref, pickup


def matrix():
    for i, seed in enumerate(SEEDS):
        for rho in CORRELATIONS:
            train, cov, trials = cases(seed, rho)
            rng = np.random.default_rng([seed, 1])
            guards = rng.normal(size=(4, 8)) @ np.linalg.cholesky(cov).T
            unequal = [(rng.uniform(.65, .9), 1), (rng.uniform(1.1, 1.35), -1)]
            if i % 2:
                unequal.reverse()
            sensor = np.random.default_rng([seed, 6])
            cal = np.column_stack((train[:, ::4], sensor.normal(size=(len(train), 2))))
            errors = sensor.normal(size=(len(trials[0][1]), 2))
            for regime, initial in [('flat', [(1., 0), (1., 0)]), ('unequal', unequal)]:
                drive, fit = pilots(rng, cov, initial)
                rows = [(case, x, ref, np.column_stack((x[2:-2, ::4], pickup+errors)))
                        for case, x, ref, pickup in analog_paths(seed, trials, initial, guards)]
                yield seed, rho, regime, train, cov, drive, fit, cal, rows


def stage(target):
    raw = dict(calibration=[], covariance=[], drive=[], initial=[], voltage=[])
    paired = dict(calibration=[], active_covariance=[], voltage=[])
    for _, _, _, train, cov, drive, fit, cal, rows in matrix():
        raw['calibration'].append(train)
        raw['covariance'].append(cov)
        raw['drive'].append(drive)
        raw['initial'].append(fit)
        # The eight monitor interventions reuse the two original alias clips.
        raw['voltage'].append([r[1] for r in rows[:-8]])
        paired['calibration'].append(cal)
        paired['active_covariance'].append(cov[::4, ::4])
        paired['voltage'].append([r[3] for r in rows])
    for name, arrays in [('raw', raw), ('paired', paired)]:
        with Path(f'{target}-{name}.npz').open('xb') as f:
            np.savez(f, **arrays)


def sealed(target, name):
    a, b = [Path(f'{target}-{name}-{i}.json').read_bytes() for i in (1, 2)]
    if a != b:
        raise ValueError(f'{name} forecasts disagree')
    return json.loads(a)


def score(target):
    baseline, paired = sealed(target, 'raw'), sealed(target, 'paired')
    rows = []
    for session, original, forecasts in zip(matrix(), baseline, paired, strict=True):
        seed, rho, regime, *_, trials = session
        previous = {r[0]: p for r, p in zip(trials[:-8], original, strict=True)}
        if previous['alias_only'] != previous['alias_pair']:
            raise ValueError('identical original observations produced different fits')
        inputs = {r[0]: p for r, p in zip(trials, forecasts, strict=True)}
        if inputs['upstream_alias_only'] != inputs['upstream_alias_pair']:
            raise ValueError('upstream controls must be observationally identical')
        if inputs['alias_only']['voltage'] == inputs['alias_pair']['voltage']:
            raise ValueError('matched monitor failed to separate inputs')
        for (case, x, ref, y), pred in zip(trials, forecasts, strict=True):
            base = previous[case if case in previous else case.split('_', 1)[1]]
            if base['voltage'] != sha256(x).hexdigest() or pred['voltage'] != sha256(y).hexdigest():
                raise ValueError('wrong recording')
            arms = {k: base['arms'][k] for k in ('joint', 'stable', 'local')}
            arms.update((k, pred[k]) for k in ('monitor_joint', 'monitor_union'))
            metrics = {k: measure(ref, a['final']) for k, a in arms.items()}
            rows.append(dict(seed=seed, rho=rho, regime=regime, case=case, metrics=metrics,
                             seeds=measure(ref, pred['monitor_union']['seeds']), budget=pred['budget'],
                             search={k: {s: pred[k][s] for s in ('components', 'truncated', 'search')}
                                     for k in ('monitor_joint', 'monitor_union')}))
    return rows


def aggregate(rows, spec):
    cells, cases = defaultdict(list), defaultdict(list)
    search = defaultdict(Counter)
    budget = Counter()
    different = Counter()
    for row in rows:
        cells[row['regime'], row['rho'], row['case']].append(row)
        cases[row['case']].append(row)
        budget.update(row['budget'])
        for arm, m in row['metrics'].items():
            if m[0] != m[3]:
                different[arm] += 1
        for arm, s in row['search'].items():
            search[arm].update(s['search'])
            search[arm].update(components=s['components'], truncated=s['truncated'])
    groups = spec['groups']
    expected = {(g, r, c) for g in spec['regimes'] for r in spec['correlations']
                for names in groups.values() for c in names}
    if cells.keys() != expected or any([row['seed'] for row in v] != spec['seeds'] for v in cells.values()):
        raise ValueError('missing or duplicate conditions')
    strata, sections = [], {}
    for group, names in groups.items():
        subset = [row for c in names for row in cases[c]]
        vetoes = {'joint': [], 'stable': []}
        for (g, r, c), cell in cells.items():
            if c not in names:
                continue
            result = summarize(cell)
            test = result['monitor_union']
            for arm, failures in vetoes.items():
                control = result[arm]
                for i, metric in [(1, 'FP'), (2, 'FN')]:
                    if test[i] > control[i]:
                        failures.append([g, r, c, metric, test[i]-control[i]])
                if arm == 'joint' and c == 'gap_0' and r == .85:
                    if test[5] is None or control[5] is None or test[5] <= control[5]:
                        failures.append([g, r, c, 'F1', [test[5], control[5]]])
            strata.append(dict(regime=g, rho=r, case=c, outcomes=result,
                               by_seed=[[row['metrics'][a][:3] for a in spec['arms']] for row in cell],
                               monitor_median_us=[row['metrics']['monitor_union'][4] for row in cell]))
        sections[group] = dict(clips=len(subset), outcomes=summarize(subset), vetoes=vetoes)
    fewer = sections['primary']['outcomes']['monitor_union'][2] < sections['primary']['outcomes']['stable'][2]
    silent = not any(row['metrics']['monitor_union'][1] for row in cases['upstream_alias_only'])
    passed = fewer and silent and not any(v for s in sections.values() for v in s['vetoes'].values())
    return dict(sections=sections, strata=strata, search=search, budget=budget, passed=passed,
                fewer_primary_misses=fewer, no_identical_input_calls=silent,
                hungarian_count_differences=different, by_case={k: summarize(v) for k, v in cases.items()})


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage(sys.argv[2])
    elif sys.argv[1] == 'score':
        print(json.dumps(score(sys.argv[2]), sort_keys=True, allow_nan=False))
    elif sys.argv[1] == 'aggregate':
        data, protocol = (json.loads(Path(p).read_bytes()) for p in sys.argv[2:])
        print(json.dumps(aggregate(data, protocol), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('stage prefix | score prefix | aggregate scores.json protocol.json')
