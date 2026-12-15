"""ADR-29 production controls. Run from the sorter directory with single-thread CPU settings.

Pass a fresh output directory and the fixed transient_controls.py voltage archive
alongside the v4 transient-{1,2,score}.json receipts. Keep replays outside Git.
"""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch

import autopsy_v4 as audit
from gensort.inference.wideband import production


def transient_parity(directory, baseline, expected):
    """Compare every prediction and metric; report search effort separately."""
    changes = {}
    hashes = {}
    for key in ('1', '2', 'score'):
        name = f'transient-{key}.json'
        old, new = baseline/name, directory/name
        audit.check(sha256(old.read_bytes()).hexdigest(), expected[key], name)
        hashes[key] = sha256(new.read_bytes()).hexdigest()

        def rows(path):
            data = audit.load(path)
            if key == 'score':
                audit.check(data['forecast_sha256'], expected['1'] if path == old else hashes['1'], name)
                return data['rows']
            return [row for group in data for row in group]

        before, after = rows(old), rows(new)
        changes[key] = sum(a != b for a, b in zip(before, after, strict=True))
        for a, b in zip(before, after, strict=True):
            for arm, old_arm in a['arms'].items():
                new_arm = b['arms'][arm]
                # Extra singleton trials increase the optimizer counts and
                # can complete a previously truncated component.
                if new_arm.pop('truncated') > old_arm.pop('truncated'):
                    raise ValueError(f'{name} {arm}: more truncated components')
                if sum(new_arm.pop('search').values()) < sum(old_arm.pop('search').values()):
                    raise ValueError(f'{name} {arm}: fewer hypotheses searched')
        if before != after or len(after) != 300:
            raise ValueError(f'{name}: changed transient predictions or metrics')
    return dict(rows=300, sha256=hashes, rows_with_search_count_changes=changes,
                exact_forecasts_and_scores=True, replay_parity=hashes['1'] == hashes['2'])


def controls(directory, archive):
    previous = audit.load(Path('verification/production_precision_v4.json'))['checks']
    directory.mkdir(exist_ok=False)

    def run(name, script, *args):
        path = directory/f'{name}.json'
        with path.open('xb') as out:
            subprocess.run([sys.executable, f'scripts/{script}.py', *args], stdout=out, check=True)
        return path

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    def case(b, ref, tags):
        voltage = sha256(b.raw).hexdigest()
        fit = production(b)
        audit.check(sha256(b.raw).hexdigest(), voltage, 'unchanged input')
        events = fit.refinement.events
        trains = audit.trains(events)
        row = dict(events=len(events), digest=audit.digest(trains), voltage_sha256=voltage)
        if ref:
            row['scores'] = audit.benchmark_ring.scores(ref, trains, b.clock.rate_hz, tags)
        return row

    ring = {}
    for seed in ('730217', '730219'):
        row = audit.load(run(f'ring-{seed}', 'benchmark_ring', 'pairs', seed))['results']['ring']
        total = row['mapped_events']+row['tp']+row['fn']
        f1 = Fraction(2*row['tp'], total)
        # A burst denominator cannot exceed the number of reference spikes.
        burst = Fraction(row['by_type_recall']['burst']).limit_denominator(row['tp']+row['fn'])
        audit.check(float(burst), row['by_type_recall']['burst'], 'burst ratio')
        passed = f1 >= Fraction(89, 100) and burst >= Fraction(97, 100)
        ring[seed] = dict(**row, call_delta=row['events']-previous['ring'][seed]['events'],
                          f1_exact=str(f1), burst_exact=str(burst), passed=passed)
    identity = run('identity', 'identity_audit')
    identity_hash = digest(identity)
    identity_count = len(audit.load(identity))
    transient = {str(i): run(f'transient-{i}', 'shared_transient', archive) for i in (1, 2)}
    transient['score'] = run('transient-score', 'transient_controls', 'score', *transient.values())
    shared = transient_parity(directory, archive.parent, previous['shared_transient']['sha256'])
    noise = {key: len(production(b).refinement.events) for key, b, _ in audit.identity.cases()
             if key.endswith(':noise')}
    hybrid = {key: case(b, ref, tags) for key, b, ref, tags in audit.identity.injections()}
    neighborhood = {}
    for name in previous['neighborhood']:
        key, seed = name.split(':')
        row = case(*audit.neighborhood_audit.fixture(key, int(seed)))
        neighborhood[name] = row
        if key in ('white', 'common', 'transient'):
            noise[name] = row['events']
    passed = dict(noise=len(noise) == 11 and not any(noise.values()),
                  identity=identity_count == 34 and identity_hash == previous['identity']['sha256'],
                  shared_transient=shared['replay_parity'],
                  ring=all(row['passed'] for row in ring.values()),
                  hybrid=len(hybrid) == 8 and hybrid == previous['hybrid'],
                  neighborhood=len(neighborhood) == 14 and neighborhood == previous['neighborhood'])
    return dict(baseline='40c915f', passed=passed, ring=ring, noise=noise,
                identity=dict(cases=identity_count, sha256=identity_hash),
                shared_transient=shared, hybrid=hybrid, neighborhood=neighborhood)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = controls(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(report['passed'].values()):
        raise SystemExit(1)
