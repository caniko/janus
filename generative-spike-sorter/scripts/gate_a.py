"""Independent evaluation process. Labels and generator never enter the fit process."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import lfilter
from gensort.evaluation import _match_times
from gensort.inference.native import THREADS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/gate_a.json'


def simulate(n, seed, units, family):
    rng = np.random.default_rng(seed)
    y = lfilter([1.], [1.,-.16], rng.normal(size=(n,4)) + .18*rng.normal(size=(n,1)),axis=0)
    truth = [[] for _ in range(units)]
    lag = np.arange(-18,19)
    if units:
        for center in range(150,n-150,210):
            u = int(rng.integers(units))
            channel = 0 if family=='identical' else u
            t = center+int(rng.integers(-45,46))
            phase = rng.uniform(-.45,.45)
            truth[u].append(t+phase)
            x = (lag-phase)/(1.65+.15*channel)
            wave = 1/(1+x*x) if family=='lorentzian' else np.exp(-x*x/2)
            footprint = np.full(4,.06)
            footprint[channel] = 1.
            y[t+lag] += (-1)**channel * rng.uniform(16.,19.) * wave[:,None]*footprint
    return y, [np.asarray(t) for t in truth]


def score(truth, predicted, fs, ms):
    pairs = {(i,j):_match_times(a,b,fs*ms/1000) for i,a in enumerate(truth) for j,b in enumerate(predicted)}
    counts = np.zeros((len(truth),len(predicted)),dtype=int)
    for key, matches in pairs.items():
        counts[key] = len(matches)
    mapping = {int(i):int(j) for i,j in zip(*linear_sum_assignment(-counts)) if counts[i,j]}
    errors = [abs(truth[i][a]-predicted[j][b]) for i,j in mapping.items() for a,b in pairs[i,j]]
    tp, n, m = len(errors), sum(map(len,truth)), sum(map(len,predicted))
    per_unit = [2*int(counts[i,mapping[i]])/(len(t)+len(predicted[mapping[i]])) if i in mapping else 0.
                for i,t in enumerate(truth)]
    return dict(tp=tp, fp=m-tp, fn=n-tp, precision=tp/m if m else float(not n), recall=tp/n if n else 1.,
                micro_f1=2*tp/(n+m) if n+m else None, macro_f1=float(np.mean(per_unit)) if n else None,
                per_unit_f1=per_unit, assignment=mapping, unmatched_predicted=sorted(set(range(len(predicted)))-set(mapping.values())),
                missed=sorted(set(range(len(truth)))-set(mapping)), matches=counts.tolist(),
                mean_abs_samples=float(np.mean(errors)) if tp else None,
                mean_abs_seconds=float(np.mean(errors)/fs) if tp else None)


def fit(directory, dest, fs):
    subprocess.run([sys.executable, ROOT/'scripts/discover.py', '--voltage-uv', 'voltage.npy',
                    '--rate-hz',str(fs),'--clock','adc','--group','tet','--output',dest],
                   cwd=directory, env=os.environ | THREADS | {'PYTHONPATH':str(ROOT/'src')},
                   check=True,timeout=45)
    return json.loads((dest/'report.json').read_text())


def benchmark(output):
    config = json.loads(CONFIG.read_text())
    fs = config['rate_hz']
    output = output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    cases = {}
    for name, params in config['cases'].items():
        y, truth = simulate(config['frames'],**params)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.save(folder/'voltage.npy',y)
            report = fit(folder, output/name, fs)
            renamed = {f'other-{i}':t for i,t in enumerate(reversed(truth))}
            replay = fit(folder,folder/'repeat',fs)
        events = json.loads((output/name/'proposals.json').read_text())['tables']['events']
        predicted = [np.array([e['sample_index']+e['fractional_offset'] for e in events if e['unit_id']==u['id']])
                     for u in report['units']]
        scores = {str(ms):score(truth,predicted,fs,ms) for ms in config['tolerances_ms']}
        rule = config['easy_criteria']
        s = scores[str(rule['tolerance_ms'])]
        same = report['hashes']==replay['hashes'] and report['status']==replay['status']
        invariant = score(list(renamed.values()),predicted,fs,rule['tolerance_ms'])['micro_f1']==s['micro_f1']
        if name == 'null':
            passed = not predicted and report['status'] in ('no_eligible_candidates','low_support','no_supported_units')
        elif name == 'identical':
            passed = len(predicted)==1 and 'identity_unresolved_within_cluster' in report['flags']
        else:
            passed = (len(predicted)==len(truth) and s['micro_f1'] >= rule['minimum_micro_f1']
                      and min(s['per_unit_f1']) >= rule['minimum_per_unit_f1'])
        cases[name] = dict(passed=bool(passed and same and invariant), repeated=same, label_invariant=invariant,
                           metrics=scores, **report)
        print(name, cases[name]['passed'],report['status'],len(predicted),s['micro_f1'],report['candidate_status'],flush=True)
    paths = [CONFIG,Path(__file__), ROOT/'scripts/discover.py', ROOT/'requirements-linux-x86_64-cp312.lock',
             *sorted((ROOT/'src/gensort').rglob('*.py'))]
    result = dict(config=config, sha256={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths},
                  cases=cases, gate_a='blocked_no_real_ncs')
    (output/'benchmark.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    return all(c['passed'] for c in cases.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,required=True)
    sys.exit(0 if benchmark(parser.parse_args().output) else 1)
