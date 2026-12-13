"""Frozen transductive synthetic evaluation; invoke voltage worker before constructing references."""
from hashlib import sha256
import base64
import json
from pathlib import Path
import sys
import zlib
import numpy as np
import torch
from scipy.signal import find_peaks,lfilter
from scipy.optimize import linear_sum_assignment
from gensort.contracts import Clock,Block
from gensort.inference import discover
from gensort.inference.transfer import matched_seeds
from gensort.inference.refine import refine
from gensort.objective import fit_noise


def simulate(config,seed,case):
    n = config['frames']
    rng = np.random.default_rng(seed)
    y = lfilter([1.],[1.,-.28],rng.normal(size=(n,4))+.25*rng.normal(size=(n,1)),axis=0)
    truth = {}
    if case!='noise':
        for k in range(2):
            footprint = rng.uniform(-.12,.12,4)
            footprint[k] = -1.
            width = rng.uniform(1.3,1.9)
            events = []
            for i,t in enumerate(range(200,n-500,360)):
                lag = (i%10) if case=='collision' and i%3==0 else 156
                at = t+k*lag+rng.uniform(-.45,.45)
                x = np.arange(t+k*lag-15,t+k*lag+30)-at
                pulse = np.exp(-abs(x)/width)-.22*np.exp(-abs(x-5)/3.)
                gain = 5. if case=='attenuated' and i%2 else 29.
                y[t+k*lag-15:t+k*lag+30] += gain*pulse[:,None]*footprint
                events.append(at)
            truth[str(k)] = events
    return y,truth


def predict(y,rate):
    b = Block(Clock('clip','adc',len(y),0.,float(rate)),0,tuple('abcd'),('g',)*4,y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)
    simple = {}
    for i,x in enumerate(y.T):
        z = np.median(x)-x
        peaks,_ = find_peaks(z,height=6*np.median(abs(z))/.67448975,distance=20)
        if len(peaks):
            simple[str(i)] = peaks.tolist()
    r = discover(b,shared_windows=True)
    def trains(rows):
        out = {}
        for e in rows:
            out.setdefault(e.unit_id,[]).append(e.sample_index+e.fractional_offset)
        return out
    report = dict(status=r.status,flags=r.flags,units=len(r.units))
    methods = dict(threshold=simple,P1=trains(r.events),refined={})
    if r.units:
        clean = np.ones(len(y),bool)
        for c in r.candidates:
            t = c['sample_index']
            clean[max(0,t-32):t+33] = False
        noise,_ = fit_noise(y,b.valid,clean)
        seeds = matched_seeds(b,r.units,r.coefficients)
        result = refine(b,noise,r.units,r.coefficients,seeds,hypotheses=4,iterations=16)
        methods['refined'] = trains(result.events)
        report.update(proposed=len(seeds),rejected=len(result.rejected),penalty=12.,
                      gain=sum(t['before']-t['after'] for t in result.trace if 'before' in t),
                      truncated=sum(t.get('truncated',False) for t in result.trace))
    return methods,report


def hard(reference,output,tol):
    from gensort.evaluation import _match_times
    a,b = sorted(reference),sorted(output)
    pairs = {(i,j):_match_times(np.array(reference[u]),np.array(output[v]),tol) for i,u in enumerate(a) for j,v in enumerate(b)}
    n = np.zeros((len(a),len(b)))
    for k,m in pairs.items():
        n[k] = len(m)
    mapping = {}
    errors = []
    per_unit = {}
    for i,j in zip(*linear_sum_assignment(-n)):
        if n[i,j]:
            mapping[a[i]] = b[j]
            errors.extend(abs(reference[a[i]][x]-output[b[j]][y]) for x,y in pairs[i,j])
    for i,key in enumerate(a):
        j = b.index(mapping[key]) if key in mapping else None
        per_unit[key] = 0. if j is None else 2*n[i,j]/(len(reference[key])+len(output[b[j]]))
    total = sum(map(len,reference.values()))
    detected = sum(map(len,output.values()))
    return dict(mapping=mapping,unmatched=sorted(set(b)-set(mapping.values())),missed=sorted(set(a)-set(mapping)),
                tp=len(errors),fp=detected-len(errors),fn=total-len(errors),per_unit_f1=per_unit,
                macro_f1=float(np.mean(list(per_unit.values()))) if a else None,
                micro_f1=2*len(errors)/(total+detected) if total+detected else None,
                median_absolute_samples=float(np.median(errors)) if errors else None)


def evaluate(config):
    results = {}
    for seed in config['test_seeds']:
        for case in config['cases']:
            y,reference = simulate(config,seed,case)
            methods,fit = predict(y,config['rate'])
            results[f'{seed}:{case}'] = dict(voltage_sha256=sha256(y.tobytes()).hexdigest(),methods=methods,reference=reference,fit=fit)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    from gensort.reference_scores import draw_bank,evaluate_bank
    for idx,run in enumerate(results.values()):
        ref = run['reference']
        if ref:
            times = ref['0'][:8]
            stop = times[-1]+60
            bank,meta = draw_bank([.9]*len(times),config['reference_seed']+idx)
            meta.update(candidate_ids=[f'0:{j}' for j in range(len(times))],positions=times,eligible=[0.,stop],
                        timing_uncertainty=None,segment='clip',provenance='synthetic unit 0, first eight events only',excluded=len(ref['0'])-8)
            run['bank'] = meta
        run['scores'] = {}
        for tolerance in config['tolerances_ms']:
            tol = tolerance*config['rate']/1000
            row = {}
            for name,pred in run['methods'].items():
                row[name] = dict(exhaustive=hard(ref,pred,tol))
                if ref:
                    short = {k:[v for v in x if v<stop] for k,x in pred.items()}
                    measure = evaluate_bank(times,bank,short,tol)
                    # Counts plus published formula reconstruct all per-draw ratios losslessly.
                    count = np.asarray(measure.pop('counts_tp_fp_fn'),dtype='<i4')
                    measure.pop('draws')
                    measure['tp_fp_fn_le_i32_zlib_b64'] = base64.b64encode(zlib.compress(count.tobytes())).decode()
                    row[name]['partial'] = measure
            run['scores'][str(tolerance)] = row
    return dict(results=results,protocol=config,score_type='uncalibrated',biological_validation='pending',
                scope='One continuous segment per clip, no exclusions except partial interval. No paper replication. Hungarian count match; partial map by mean Jaccard. No population inference.')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(evaluate(json.loads(Path('configs/independent_eval.json').read_text())),allow_nan=False))
