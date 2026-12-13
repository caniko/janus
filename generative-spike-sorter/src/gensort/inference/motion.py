"""Local affine field on one gap-free clock. Coordinates are relative, not anatomy."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear
import torch


@dataclass(frozen=True)
class Trajectory:
    basis: np.ndarray
    mass: np.ndarray
    velocity: np.ndarray
    reference_s: float


def spline(times_s, breaks_s):
    """Clamped cubic; omit first coefficient to enforce u(t0)=0. No extrapolation."""
    t,b = (np.asarray(v,dtype=np.float64) for v in (times_s,breaks_s))
    if (any(v.ndim!=1 or len(v)<2 or not np.isfinite(v).all() or np.any(np.diff(v)<=0) for v in (t,b))
            or t[0]!=b[0] or t[-1]!=b[-1] or not np.allclose(np.diff(t),t[1]-t[0],rtol=1e-7,atol=1e-12)):
        raise ValueError('one regular segment and matching break endpoints required')
    basis = BSpline(np.pad(b,(3,3),mode='edge'),np.eye(len(b)+2)[:,1:],3,extrapolate=False)
    # Four-point Gaussian quadrature integrates all products through degree 7.
    x,w = np.polynomial.legendre.leggauss(4)
    width = np.diff(b)[:,None]/2
    points = (b[:-1,None]+width*(x+1)).ravel()
    def gram(order):
        a = basis(points,nu=order)
        return a.T @ ((width*w).reshape(-1,1)*a)
    return Trajectory(basis(t),gram(0),gram(1),float(t[0]))


def translation(contacts,axes):
    """Fixed identity rotation. Only metadata-approved Cartesian axes are columns."""
    if contacts<1 or not axes or len(set(axes))!=len(axes) or not set(axes)<=set('xyz'):
        raise ValueError('explicit unique allowed axes required')
    return np.broadcast_to(np.eye(3)[:,['xyz'.index(k) for k in axes]],(contacts,3,len(axes)))


def design(curve,modes,gradient_uv_um):
    """Measured-domain derivative of fixed voltage (time, contact, xyz)."""
    if (gradient_uv_um.shape!=(len(curve.basis),len(modes),3) or modes.shape[1]!=3
            or not np.isfinite(modes).all() or not np.isfinite(gradient_uv_um).all()):
        raise ValueError('invalid calibration grid')
    response = np.einsum('tcd,cdm->tcm',gradient_uv_um,modes)
    return (curve.basis.T[:,None,:,None]*response.transpose(2,0,1)[None]).reshape(-1,*response.shape[:2])


def fit_relative(objective,voltage_uv,fixed_uv,curve,modes,gradient_uv_um,*,bounds_um,velocity,stiffness=None,nuisance=()):
    """Bounded linear step; velocity in s/um², deformation precision in 1/(s um²).

    Nuisance columns profile out possible template confounds for identification
    only. Scores are conditional Gaussian differences, never probabilities.
    """
    m = modes.shape[-1]
    k = np.zeros((m,m)) if stiffness is None else np.asarray(stiffness,dtype=np.float64)
    bounds = np.asarray(bounds_um,dtype=np.float64)
    if (not m or bounds.shape!=(m,) or not np.isfinite(bounds).all() or min(bounds)<=0
            or velocity<0 or not np.isfinite(velocity) or k.shape!=(m,m) or not np.isfinite(k).all()
            or not np.allclose(k,k.T) or np.linalg.eigvalsh(k).min() < -1e-10 or objective.empty_frames):
        raise ValueError('invalid bounds, stiffness or discontinuous segment')
    cols = design(curve,modes,gradient_uv_um)
    def white(v):
        return torch.cat([x.flatten() for x in objective.whiten(torch.as_tensor(v,dtype=torch.float64))])
    target = white(voltage_uv)-white(fixed_uv)
    jac = torch.stack([white(v) for v in cols],dim=1)
    profile = jac
    if len(nuisance):
        other = torch.stack([white(v) for v in nuisance],dim=1)
        profile = jac-other @ (torch.linalg.pinv(other) @ jac)
    singular = torch.linalg.svdvals(profile).numpy()
    prior = velocity*np.kron(curve.velocity,np.eye(m))+np.kron(curve.mass,k)
    eigen,vectors = np.linalg.eigh(prior)
    root = np.sqrt(eigen.clip(min=0))[:,None]*vectors.T
    limit = np.tile(bounds,curve.basis.shape[1])
    result = lsq_linear(np.vstack((jac.numpy(),root)),np.r_[target.numpy(),np.zeros(len(limit))],
                        bounds=(-limit,limit),method='bvls',max_iter=100,tol=1e-11)
    controls = torch.from_numpy(result.x)
    delta = jac @ controls
    gain = float(.5*(target.square().sum()-(target-delta).square().sum()))
    cost = float(.5*result.x @ prior @ result.x)
    # Require information in every direction and improvement over fixed geometry.
    rank = int(np.sum(singular>max(1e-8,1e-6*float(torch.linalg.norm(jac)))))
    status = 'supported_local'
    if not result.success:
        status = 'iteration_budget'
    elif rank<len(limit):
        status = 'nonidentifiable'
    elif np.any(result.active_mask):
        status = 'bound_limited'
    elif gain-cost<=.5*len(limit)*np.log(objective.scored):
        status = 'retain_fixed'
    movement = np.einsum('tm,cdm->tcd',curve.basis @ result.x.reshape(-1,m),modes)
    return dict(status=status,reference_s=curve.reference_s,likelihood_rank=rank,parameters=len(limit),
                profiled_singular_values=singular.tolist(),prior_eigenvalues=eigen.tolist(),
                gain_nats=gain,prior_cost=cost,experimental_controls_um=result.x.tolist(),
                relative_displacement_um=movement if status=='supported_local' else np.zeros_like(movement))
