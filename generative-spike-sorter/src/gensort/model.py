"""One regular segment per call. Integer centers are discrete; offsets are in samples."""
import numpy as np
from scipy.linalg import solve_banded
import torch

from .contracts import Clock


def fit_coefficients(nodes: np.ndarray) -> np.ndarray:
    """Interpolate [lag,channel] nodal values, with zero coefficients outside the grid."""
    if (nodes.ndim != 2 or len(nodes) < 3 or len(nodes) % 2 == 0 or nodes.dtype != np.float64
            or not np.isfinite(nodes).all() or not nodes.any()):
        raise ValueError('invalid nodal waveform')
    bands = np.ones((3, len(nodes)))
    bands[1] = 4.
    return solve_banded((1, 1), bands, 6.*nodes)


def cubic(x: torch.Tensor) -> torch.Tensor:
    # Squaring abs(x) would give incorrect autodiff curvature at zero.
    r = x.abs()
    return torch.where(r < 1., 4. + x.square()*(3.*r-6.), (2.-r).clamp_min(0.)**3) / 6.


def render(clock: Clock, centers: torch.Tensor, offsets: torch.Tensor,
           amplitude_rel: torch.Tensor, baseline_uv: torch.Tensor,
           shape_coeff: torch.Tensor) -> torch.Tensor:
    """Sum event-major dimensionless [event,knot,channel] shapes on their full support."""
    if clock.rate_hz is None:
        raise ValueError('explicit times require a separate evaluation operator')
    if (centers.device.type != 'cpu' or centers.dtype != torch.long or centers.ndim != 1
            or shape_coeff.ndim != 3 or shape_coeff.size(0) != centers.numel()
            or shape_coeff.size(1) < 3 or shape_coeff.size(1) % 2 == 0 or not shape_coeff.size(2)
            or any(t.shape != centers.shape for t in (offsets, amplitude_rel, baseline_uv))):
        raise ValueError('invalid event or coefficient axes')
    for t in (offsets, amplitude_rel, baseline_uv, shape_coeff):
        if t.dtype != torch.float64 or t.device.type != 'cpu' or not torch.isfinite(t).all():
            raise ValueError('finite CPU float64 required')
    half = shape_coeff.size(1)//2 + 2
    if ((centers < half).any() or (centers >= clock.length-half).any()
            or (offsets < -.5).any() or (offsets >= .5).any()
            or (amplitude_rel <= 0).any() or (baseline_uv <= 0).any()
            or not shape_coeff.ne(0).any(dim=(1, 2)).all()):
        raise ValueError('unsupported event, scale or segment boundary')
    weights = cubic(torch.arange(-2, 3) - offsets[:, None])
    # Each knot contributes at most five samples, even at a support join.
    local = sum(torch.nn.functional.pad(shape_coeff * weights[:, i, None, None],
                                        (0, 0, i, 4-i)) for i in range(5))
    local = local * (amplitude_rel * baseline_uv)[:, None, None]
    rows = centers[:, None] + torch.arange(-half, half+1)
    y = shape_coeff.new_zeros(clock.length, shape_coeff.size(2))
    return y.index_add_(0, rows.flatten(), local.flatten(0, 1))


def observed_loss(y, predicted, mask):
    """Unweighted measured-domain diagnostic; not a calibrated likelihood."""
    if (mask.dtype != torch.bool or mask.shape != y.shape or predicted.shape != y.shape
            or not mask.any() or not torch.isfinite(y[mask]).all()):
        raise ValueError('missing or invalid observations')
    return (y[mask] - predicted[mask]).square().sum() / 2
