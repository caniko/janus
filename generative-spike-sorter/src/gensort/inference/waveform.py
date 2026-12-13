"""Joint dictionary update in measured coordinates, conditional on candidate histories."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
import torch

from ..model import render
from ..objective import HISTORY


@dataclass(frozen=True)
class Dictionary:
    coefficients: np.ndarray
    baseline_amplitude_uv: np.ndarray
    attenuation: np.ndarray
    calibration: np.ndarray
    version: str
    trace: dict

    def predict(self, clock, histories):
        indices, centers, offsets, recovery = _layout(histories)
        if len(histories)!=len(self.coefficients):
            raise ValueError('dictionary / history mismatch')
        relative = (1-self.attenuation[indices]*recovery)/self.calibration[indices]
        return render(clock,centers,offsets,torch.from_numpy(relative),
                      torch.from_numpy(self.baseline_amplitude_uv[indices]),
                      torch.from_numpy(self.coefficients[indices])), relative


def _layout(histories):
    pairs = [(k,m) for k,h in enumerate(histories) for m in h.members]
    if not pairs:
        raise ValueError('no events')
    pos = torch.tensor([m[2] for k,m in pairs],dtype=torch.float64)
    centers = torch.floor(pos+.5).long()
    recovery = np.array([0. if m[3] is None else np.exp(-m[3]/8.) for k,m in pairs])
    return np.array([k for k,m in pairs]),centers,pos-centers,recovery


def normalize(coeff_uv, gains, assignment):
    # Unit L2 on the original integer knot grid; zero-extended cubic coefficients.
    padded = np.pad(coeff_uv,((0,0),(1,1),(0,0)))
    grid = (padded[:,:-2]+4*coeff_uv+padded[:,2:])/6
    norm = np.linalg.norm(grid,axis=(1,2))
    if np.any(norm<1e-10) or not np.isfinite(norm).all():
        raise ValueError('unidentified waveform')
    calibration = np.array([np.exp(np.median(np.log(gains[assignment==k]))) for k in range(len(norm))])
    return coeff_uv/norm[:,None,None],norm*calibration,calibration


def fit_waveforms(block, noise, histories, initial_uv, *, burst=True, iterations=60):
    """One fixed training segment. At least eight supported events per template.

    Shared attenuation depth per unit, time constant 8 ms. No event-specific
    shape. Times stay fixed and the ridge anchors the supplied alignment.
    """
    if (block.start or block.stop!=block.clock.length or block.clock.rate_hz is None
            or initial_uv.ndim!=3 or initial_uv.shape[0]!=len(histories) or initial_uv.dtype!=np.float64
            or initial_uv.shape[2]!=len(block.channel_ids) or iterations<1
            or any(len(h.members)<8 for h in histories)):
        raise ValueError('invalid calibration support')
    assignment, centers, offsets, recovery = _layout(histories)
    radius = initial_uv.shape[1]//2+2+HISTORY
    for i in centers.tolist():
        if i<radius or i+radius>=block.stop or not block.valid[i-radius:i+radius+1].all():
            raise ValueError('incomplete calibration support')
    obj = noise.condition(block.valid)
    observed = tuple(obj.whiten(torch.from_numpy(block.voltage())))
    reference = torch.from_numpy(initial_uv)
    depth = torch.from_numpy(recovery)
    ones = torch.ones_like(depth)
    n = initial_uv.size
    # Match the units of the two optimizer blocks. A depth perturbation scales
    # the whole waveform, not one coefficient.
    scale = np.maximum(1.,np.linalg.norm(initial_uv,axis=(1,2)))
    scale_tensor = torch.from_numpy(scale)
    isolated_followers = []
    for k in range(len(histories)):
        other = np.sort(centers.numpy()[assignment!=k])
        followers = centers.numpy()[(assignment==k) & (recovery>.25)]
        left = np.searchsorted(other,followers-2*radius)
        right = np.searchsorted(other,followers+2*radius,side='right')
        isolated_followers.append(int(np.sum(left==right)))

    def fn(x):
        params = torch.tensor(x,requires_grad=True)
        shape = params[:n].reshape(initial_uv.shape)
        beta = params[n:]/scale_tensor
        pred = render(block.clock,centers,offsets,1-beta[assignment]*depth,ones,shape[assignment])
        score = .5*sum((a-b).square().sum() for a,b in zip(observed,obj.whiten(pred),strict=True))
        smooth = torch.diff(shape,n=2,dim=1).square().sum()
        loss = score+obj.normalization+.01*smooth+.01*(shape-reference).square().sum()+beta.square().sum()
        return loss.item(),torch.autograd.grad(loss,params)[0].numpy()

    x = np.r_[initial_uv.ravel(),np.zeros(len(histories))]
    before = fn(x)[0]
    bounds = [(None,None)]*n + [(0.,.7*s if burst and support>=4 else 0.)
                               for s,support in zip(scale,isolated_followers)]
    result = minimize(fn,x,jac=True,method='L-BFGS-B',bounds=bounds,
                      options={'maxiter':iterations,'maxls':12,'ftol':1e-11})
    accepted = bool(np.isfinite(result.fun) and result.fun<before-1e-9)
    if accepted:
        x = result.x
    coeff = x[:n].reshape(initial_uv.shape)
    beta = x[n:]/scale
    shape,baseline,gauge = normalize(coeff,1-beta[assignment]*recovery,assignment)
    version = sha256(coeff.tobytes()+beta.tobytes()+gauge.tobytes()+np.asarray(initial_uv.shape,dtype='<i8').tobytes()).hexdigest()
    return Dictionary(shape,baseline,beta,gauge,version,
                      dict(before=before,after=float(result.fun) if accepted else before,accepted=accepted,
                           isolated_followers=isolated_followers, unsupported_depth=[i for i,nobs in enumerate(isolated_followers) if nobs<4],
                           converged=bool(result.success),iterations=int(result.nit),calibration_events=np.bincount(assignment).tolist()))
