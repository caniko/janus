"""Exact local cubic objective on complete support, with frozen AR and covariance."""
import numpy as np
import torch

from ..objective import HISTORY


def _whitened_knots(noise, unit, coeff):
    # Zero boundary for a single atom, including the complete causal AR tail.
    if (coeff.dtype!=np.float64 or len(coeff)<3 or len(coeff)%2==0
            or not np.isfinite(coeff).all() or not coeff.any()):
        raise ValueError('invalid cubic coefficient grid')
    raw = np.pad(coeff*unit.baseline_amplitude_uv,((HISTORY,HISTORY),(0,0)))
    op = noise.condition(np.ones(raw.shape,dtype=bool))
    return next(op.whiten(torch.from_numpy(raw))).numpy()


def compile_component(group, bank, cache, noise, target, start, normalization):
    """Shift commutes with the fixed linear operator on this complete block.

    Each offset is initially in [-.5,.5), then allowed to move +/-1. The
    four cardinal weights at floor(t)+[-1,0,1,2] need seven integer shifts
    per event in total. Compile all subsets into the same Gram matrix.
    """
    centers = np.array([e.sample_index-start for e in group])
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
    data = target.numpy().ravel()
    projection = rows@data
    null = normalization+.5*(data@data)

    def objective(indices, penalty):
        origins = centers[indices]
        base = np.asarray(indices)*7+2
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
