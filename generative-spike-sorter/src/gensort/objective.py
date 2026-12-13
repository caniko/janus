"""Conditional Gaussian objective on one regular, synchronized statistical domain.

One call per uninterrupted acquisition segment. Inputs are residuals in physical
microvolts, before the fixed dimensionless coordinate map. No intercept is fitted.
"""
from dataclasses import dataclass
from math import log, pi

import numpy as np
import torch
from scipy.signal import welch

HISTORY = 8
MARGIN = .001
RIDGE = 1e-6
SHRINK = .02


def _spans(mask):
    edges = np.flatnonzero(np.any(mask[1:] != mask[:-1], axis=1)) + 1
    start = 0
    for end in (*edges, len(mask)):
        yield start, int(end), np.flatnonzero(mask[start])
        start = int(end)


def _stable(phi):
    return all(np.all(abs(np.roots(np.r_[-row[::-1], 1.])) > 1+MARGIN) for row in phi)


@dataclass(frozen=True)
class Noise:
    coordinates: np.ndarray  # fitting coordinate x physical channel
    phi: np.ndarray          # fitting coordinate x lag (lag 1 first)
    covariance: np.ndarray   # innovation microvolts squared

    def __post_init__(self):
        a, p, c = self.coordinates, self.phi, self.covariance
        if (any(x.ndim != 2 or x.dtype != np.float64 or not np.isfinite(x).all() for x in (a,p,c))
                or not len(a) or len(a) != len(p) or p.shape[1] not in (0,1,2,4,8)
                or c.shape != (len(a),len(a)) or not np.allclose(c,c.T,rtol=1e-12,atol=1e-12)
                or np.linalg.matrix_rank(a) != len(a) or not _stable(p)
                or np.linalg.eigvalsh(c)[0] <= 0 or np.linalg.cond(c) > 1e10):
            raise ValueError('invalid coordinates, unstable AR or ill-conditioned covariance')

    def condition(self, valid):
        return Conditional(self, valid)


def fit_noise(training_uv, valid, clean, *, order=4, coordinates=None):
    """Four Huber IRLS steps; common complete-case covariance with bounded row weights.

    Caller supplies training only and excludes whole spike/artifact neighborhoods
    via clean. Every retained row and its eight-sample prefix must be clean.
    """
    y = training_uv
    if (y.ndim != 2 or y.dtype != np.float64 or valid.shape != y.shape or valid.dtype != bool
            or clean.shape != (len(y),) or clean.dtype != bool or order not in (0,1,2,4,8)):
        raise ValueError('invalid training data, exclusion mask or AR order')
    a = np.eye(y.shape[1]) if coordinates is None else coordinates
    good = clean & valid.all(axis=1)
    if len(y) <= HISTORY:
        raise ValueError('insufficient joint background support')
    rows = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(good, HISTORY+1).all(axis=1)) + HISTORY
    if len(rows) < max(128, 16*len(a)):
        raise ValueError('insufficient joint background support')
    z = np.zeros((len(y),len(a)))
    z[good] = y[good] @ a.T
    target = z[rows]
    if not np.isfinite(z).all() or np.linalg.matrix_rank(target) != len(a):
        raise ValueError('invalid background: reduce exact reference null space before AR')
    phi = np.zeros((len(a),order))
    innovations = target.copy()
    if order:
        indices = rows[:,None] - np.arange(1,order+1)
        for k in range(len(a)):
            x = z[indices,k]
            ridge = RIDGE * max(1e-12, np.mean(x*x)) * len(rows) * np.eye(order)
            w = np.ones(len(rows))
            for _ in range(4):
                xt = x.T * w
                phi[k] = np.linalg.solve(xt @ x + ridge, xt @ target[:,k])
                err = target[:,k] - x @ phi[k]
                scale = max(1e-6, np.median(abs(err))/.67448975)
                w = np.minimum(1., 1.5*scale/np.maximum(abs(err),1e-12))
            innovations[:,k] = err
    scale = np.maximum(1e-6, np.median(abs(innovations),axis=0)/.67448975)
    weight = np.minimum(1., 4./np.maximum(1e-12,abs(innovations/scale).max(axis=1)))**2
    sample = (innovations.T * weight) @ innovations / weight.sum()
    cov = (1-SHRINK)*sample + SHRINK*np.diag(sample.diagonal()) + RIDGE*np.median(scale**2)*np.eye(len(a))
    return Noise(a, phi, cov), len(rows)


class Conditional:
    """Freeze run partition and marginal Cholesky factors before comparing hypotheses."""
    def __init__(self, noise, valid):
        a = noise.coordinates
        if valid.ndim != 2 or valid.shape[1] != a.shape[1] or valid.dtype != bool or not len(valid):
            raise ValueError('bad physical support')
        observed = ~((~valid) @ (a.T != 0))
        self.shape = valid.shape
        self.ncoords = len(a)
        self.runs = []
        self.scored = self.prefix = self.empty_frames = 0
        self.normalization = 0.
        for lo, hi, cols in _spans(observed):
            if not len(cols):
                self.empty_frames += hi-lo
                continue
            self.prefix += min(hi-lo,HISTORY)*len(cols)
            n = hi-lo-HISTORY
            if n <= 0:
                continue
            src = np.flatnonzero(a[cols].any(axis=0))
            transform = torch.from_numpy(a[np.ix_(cols,src)])
            chol = np.linalg.cholesky(noise.covariance[np.ix_(cols,cols)])
            self.scored += n*len(cols)
            self.normalization += n*(np.log(chol.diagonal()).sum()+.5*len(cols)*log(2*pi))
            self.runs.append((lo, hi, cols, src, transform, torch.from_numpy(noise.phi[cols]), torch.from_numpy(chol)))
        if not self.scored:
            raise ValueError('insufficient conditional support')

    def whiten(self, physical):
        if physical.shape != self.shape or physical.dtype != torch.float64 or physical.device.type != 'cpu':
            raise ValueError('expected CPU double physical voltage')
        for lo, hi, cols, src, transform, phi, chol in self.runs:
            z = physical[lo:hi,src] @ transform.T
            if not torch.isfinite(z).all():
                raise ValueError('nonfinite observed voltage')
            u = z[HISTORY:]
            for j, coefficient in enumerate(phi.T, 1):
                u = u - z[HISTORY-j:-j]*coefficient
            yield torch.linalg.solve_triangular(chol,u.T,upper=False).T

    def loss(self, voltage, prediction):
        # Never subtract masked NaNs. The same linear operator acts on both operands.
        return self.normalization + .5*sum((x-y).square().sum() for x,y in
                                          zip(self.whiten(voltage), self.whiten(prediction), strict=True))

    def diagnostics(self, heldout_residual):
        """Development screen, not a significance test or posterior calibration."""
        lags = np.arange(9)
        total = np.zeros((len(lags),self.ncoords,self.ncoords))
        pairs = np.zeros_like(total)
        spectra = []
        for run, white in zip(self.runs,self.whiten(heldout_residual),strict=True):
            cols = run[2]
            z = white.detach().numpy()
            for lag in lags[:len(z)]:
                ix = np.ix_(cols,cols)
                total[lag][ix] += z[:len(z)-lag].T @ z[lag:]
                pairs[lag][ix] += len(z)-lag
            if len(z) >= 512 and len(cols)==self.ncoords:
                for half in np.array_split(z,2):
                    psd = welch(half,axis=0,nperseg=128)[1][1:]
                    spectra.append(psd.reshape(4,16,-1).mean(axis=1)/2)
        moments = total / np.maximum(pairs,1)
        variance = moments[0].diagonal()
        corr = moments / np.sqrt(np.maximum(1e-24,np.outer(variance,variance)))
        error = max(abs(corr[0]-np.eye(self.ncoords)).max(),abs(corr[1:]).max())
        status = 'adequate_development_only'
        if pairs.min() < 1024 or not spectra:
            status = 'insufficient_support'
        elif error > .08 or abs(variance-1).max() > .2 or abs(np.asarray(spectra)-1).max() > .5:
            status = 'noise_model_inadequate'
        return dict(status=status, scored=self.scored, conditional_prefix=self.prefix, empty_frames=self.empty_frames,
                    min_pairs=int(pairs.min()), max_correlation_error=float(error), variance=variance.tolist(),
                    lag_moments_normalized=corr.tolist(), psd_bands=np.asarray(spectra).tolist(), calibrated=False)
