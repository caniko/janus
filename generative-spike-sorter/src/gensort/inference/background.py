"""Slow development nuisance fit. This is not an LFP/SWR analysis product."""
from math import lgamma, log, pi

import numpy as np
import torch


def student_loss(conditional, observed, predicted, *, df=5.):
    """Elliptical Student innovations. Omega is scale, not t covariance."""
    if not np.isfinite(df) or df<=2:
        raise ValueError('finite df > 2 required')
    total = conditional.normalization
    for a,b in zip(conditional.whiten(observed),conditional.whiten(predicted),strict=True):
        n,d = a.shape
        total += n*(lgamma(df/2)-lgamma((df+d)/2)+d/2*log(df/2))
        total = total + .5*(df+d)*torch.log1p((a-b).square().sum(dim=1)/df).sum()
    return total


def background(block, noise, clean, *, slow=True):
    """Fit only on supplied development block excluding event/artifact support.

    Null = channel offsets. Alternative adds one common-mode sine/cosine pair
    at the fundamental of this block (at most 5 Hz). Freeze during event fits.
    """
    rate = block.clock.rate_hz
    n,d = block.raw.shape
    if rate is None or clean.shape!=(n,) or clean.dtype!=bool or (slow and n/rate<.2):
        raise ValueError('invalid background interval')
    mask = block.valid & clean[:,None]
    objective = noise.condition(mask)
    if objective.scored<128*d:
        raise ValueError('insufficient background support')
    design = torch.zeros((d+2*int(slow),n,d),dtype=torch.float64)
    design[:d] = torch.eye(d)[:,None,:]
    if slow:
        t = torch.arange(n,dtype=torch.float64)*(2*pi/n)
        design[-2] = torch.sin(t)[:,None]
        design[-1] = torch.cos(t)[:,None]

    def vector(v):
        return torch.cat([run.flatten() for run in objective.whiten(v)]).numpy()

    y = vector(torch.from_numpy(block.voltage()))
    x = np.column_stack([vector(column) for column in design])
    if np.linalg.matrix_rank(x)!=x.shape[1]:
        raise ValueError('unidentified background in fitting coordinates')
    w = np.ones_like(y)
    for _ in range(4):
        xt = x.T*w
        coeff = np.linalg.solve(xt @ x + .01*np.eye(x.shape[1]),xt @ y)
        w = np.minimum(1.,2./np.maximum(1e-12,abs(y-x @ coeff)))
    return torch.einsum('k,ktc->tc',torch.from_numpy(coeff),design)
