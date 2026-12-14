"""Exact local cubic objective on complete support, with frozen AR and covariance."""
import numpy as np
import torch
from scipy.sparse import bsr_matrix

from ..objective import HISTORY


def _whitened_knots(noise, unit, coeff):
    # Zero boundary for a single atom, including the complete causal AR tail.
    if (coeff.dtype!=np.float64 or len(coeff)<3 or len(coeff)%2==0
            or not np.isfinite(coeff).all() or not coeff.any()):
        raise ValueError('invalid cubic coefficient grid')
    raw = np.pad(coeff*unit.baseline_amplitude_uv,((HISTORY,HISTORY),(0,0)))
    op = noise.condition(np.ones(raw.shape,dtype=bool))
    return next(op.whiten(torch.from_numpy(raw))).numpy()


def _overlap_gram(group, centers, bank, cache, noise, target):
    """Seven-by-seven blocks only where shifted innovation tails intersect."""
    n = len(group)
    half = len(bank[group[0].key][1])//2
    width = 2*half+1+HISTORY+6
    order = np.argsort(centers, kind='stable')
    times = centers[order]
    lo = np.searchsorted(times,times-width,side='right')
    hi = np.searchsorted(times,times+width)
    # Bound both the block matrix and the bank of shifted local kernels.
    # Dense piles of simultaneous seeds can exhaust even a sparse budget.
    entries = int((hi-lo).sum())
    keys = {e.key for e in group}
    if entries*49 + len(keys)*7*width*target.shape[1] > 2**20:
        return None
    shifted = {}
    for key in keys:
        if key not in cache:
            cache[key] = _whitened_knots(noise,*bank[key])
        knots = cache[key]
        rows = np.zeros((7,width,knots.shape[1]))
        for k in range(7):
            rows[k,k:k+len(knots)] = knots
        shifted[key] = rows
    kernels = [shifted[group[i].key] for i in order]
    blocks = np.empty((entries,7,7))
    columns = np.empty(entries,dtype=np.int32)
    ptr = np.empty(n+1,dtype=np.int32)
    ptr[0] = 0
    np.cumsum(hi-lo,out=ptr[1:])
    projection = np.empty((n,7))
    for i,a in enumerate(kernels):
        begin = times[i]-half-HISTORY-3
        projection[i] = a.reshape(7,-1) @ target[begin:begin+width].ravel()
        columns[ptr[i]:ptr[i+1]] = np.arange(lo[i],hi[i])
        for j in range(i,hi[i]):
            lag = times[j]-times[i]
            left = a[:,lag:].reshape(7,-1)
            right = kernels[j][:,:width-lag].reshape(7,-1)
            block = blocks[ptr[i]+j-lo[i]]
            np.matmul(left,right.T,out=block)
            if j!=i:
                blocks[ptr[j]+i-lo[j]] = block.T
    gram = bsr_matrix((blocks,columns,ptr),shape=(7*n,7*n))
    return gram,projection.ravel(),np.argsort(order)


def compile_component(group, bank, cache, noise, target, start, normalization):
    """Shift commutes with the fixed linear operator on this complete block.

    Each offset is initially in [-.5,.5), then allowed to move +/-1. The
    four cardinal weights at floor(t)+[-1,0,1,2] need seven integer shifts
    per event in total. Compile all subsets into the same Gram matrix.
    Return None when the compact representation exceeds the workspace cap.
    """
    centers = np.array([e.sample_index-start for e in group])
    data = target.numpy().ravel()
    if len(group)<=8 and len(group)*7*data.size<=2**20:
        design = np.zeros((len(group),7,*target.shape))
        for i,e in enumerate(group):
            unit,c = bank[e.key]
            if e.key not in cache:
                cache[e.key] = _whitened_knots(noise,unit,c)
            z = cache[e.key]
            begin = centers[i]-len(c)//2-HISTORY-3
            for k in range(7):
                design[i,k,begin+k:begin+k+len(z)] = z
        rows = design.reshape(len(group)*7,-1)
        gram = rows@rows.T
        projection = rows@data
        slots = None
    else:
        compiled = _overlap_gram(group,centers,bank,cache,noise,data.reshape(target.shape))
        if compiled is None:
            return None
        gram,projection,slots = compiled
    null = normalization+.5*(data@data)

    def objective(indices, penalty):
        origins = centers[indices]
        base = (np.asarray(indices) if slots is None else slots[indices])*7+2
        cost = null+penalty*len(indices)
        weights = np.zeros(len(projection))

        def evaluate(x):
            weights.fill(0.)
            entries = []
            for i,origin in enumerate(origins):
                shift = x[2*i]-origin
                cell = int(np.floor(shift))
                u = shift-cell
                v = 1.-u
                j = base[i]+cell
                w = (v**3,4.+u*u*(3.*u-6.),4.+v*v*(3.*v-6.),u**3)
                a = x[2*i+1]/6.
                for k in range(4):
                    weights[j+k] = a*w[k]
                entries.append((j,u,v,w))
            product = gram@weights
            loss = cost+weights@(.5*product-projection)
            delta = product-projection
            grad = np.empty_like(x)
            for i,(j,u,v,w) in enumerate(entries):
                a,b,c,d = delta[j:j+4]
                grad[2*i] = x[2*i+1]*(-v*v*a + u*(3.*u-4.)*b - v*(3.*v-4.)*c + u*u*d)/2.
                grad[2*i+1] = (w[0]*a+w[1]*b+w[2]*c+w[3]*d)/6.
            return float(loss),grad
        return evaluate
    return objective
