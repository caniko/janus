"""Evaluation only: one observed reference neuron per eligible continuous interval."""
from hashlib import sha256
import numpy as np
from .evaluation import _match_times


def draw_bank(probabilities,seed):
    p = np.asarray(probabilities,dtype='<f8')
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('invalid membership probabilities')
    rng = np.random.Generator(np.random.PCG64(seed))
    state = rng.bit_generator.state
    membership = rng.random((1000,len(p)))<p
    packed = np.packbits(membership,bitorder='little').tobytes()
    return membership,dict(model='conditionally independent Bernoulli v1',numpy=np.__version__,state=state,
                           p_t=p.tolist(),p_sha256=sha256(p.tobytes()).hexdigest(),shape=list(membership.shape),
                           membership_little_bits_hex=packed.hex(),sha256=sha256(packed).hexdigest())


def _metrics(counts):
    tp,fp,fn = counts.T
    def ratio(a,b):
        return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    return np.column_stack((ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(2*tp,2*tp+fp+fn)))


def evaluate_bank(times,membership,trains,tolerance,*,exhaustive=False):
    """One-row Hungarian: maximize mean Jaccard, sorted ID breaks ties. Never rematch draws."""
    times = np.asarray(times,dtype=float)
    if (membership.ndim!=2 or membership.dtype!=bool or membership.shape[1]!=len(times) or not len(membership)
            or not np.isfinite(tolerance) or tolerance<=0 or not np.isfinite(times).all()
            or np.any(np.diff(times)<0) or any(not np.isfinite(v).all() for v in trains.values())):
        raise ValueError('invalid draw bank or time grid')
    unique,index = np.unique(membership,axis=0,return_inverse=True)
    truth_counts = membership.sum(axis=1)
    scores = {}
    for key in sorted(trains):
        pred = np.sort(trains[key])
        matched = np.array([len(_match_times(times[row],pred,tolerance)) for row in unique])[index]
        scores[key] = (float(np.mean(matched/np.maximum(1,truth_counts+len(pred)-matched))),matched)
    mapped = max(scores,key=lambda k:scores[k][0],default=None)
    if mapped is not None and scores[mapped][0]==0:
        mapped = None
    tp = scores[mapped][1] if mapped is not None else np.zeros_like(truth_counts)
    n = sum(map(len,trains.values())) if exhaustive else len(trains.get(mapped,()))
    counts = np.column_stack((tp,n-tp,truth_counts-tp))
    metrics = _metrics(counts)
    return dict(mapped=mapped,unmatched=sorted(k for k in trains if k!=mapped),exhaustive=exhaustive,
                zero_denominator='zero',columns=['precision','recall','f1'],counts_tp_fp_fn=counts.tolist(),
                draws=metrics.tolist(),expected=metrics.mean(axis=0).tolist(),of_mean_counts=_metrics(counts.mean(axis=0,keepdims=True))[0].tolist(),
                monte_carlo_se=(metrics.std(axis=0,ddof=1)/np.sqrt(len(metrics))).tolist())


def calibration(probability,reference):
    """For independently supplied probabilities only, not profile deltas."""
    p,y = np.asarray(probability,float),np.asarray(reference,float)
    if (p.ndim!=1 or not len(p) or p.shape!=y.shape or not np.isfinite([p,y]).all() or
            np.any((p<0)|(p>1)) or not np.isin(y,[0.,1.]).all()):
        raise ValueError('probabilities and binary outcomes required')
    bins = []
    for i in range(10):
        mask = np.minimum((10*p).astype(int),9)==i
        if mask.any():
            bins.append(dict(bin=i,n=int(mask.sum()),mean=float(p[mask].mean()),observed=float(y[mask].mean())))
    correct = np.where(y,p,1-p)
    return dict(brier=float(np.mean((p-y)**2)),log_loss=float(-np.log(correct).mean()) if correct.min()>0 else 'infinite',
                reliability=bins,ece=sum(b['n']*abs(b['mean']-b['observed']) for b in bins)/len(p))
