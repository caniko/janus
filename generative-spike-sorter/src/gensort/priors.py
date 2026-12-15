"""Reference regularizers, exposed for tests but not fitted by the demo solver.

A graph Laplacian is positive semidefinite and leaves connected-component
translations unconstrained. It is not evidence that motion is identifiable.
Choose physical units and regularization coefficients in the production model.
"""

from __future__ import annotations

import numpy as np


def graph_laplacian(n_channels: int, edges: list[tuple[int, int, float]]) -> np.ndarray:
    if not isinstance(n_channels, int) or n_channels < 1:
        raise ValueError("Positive integer node count required")
    laplacian = np.zeros((n_channels, n_channels), dtype=np.float64)
    for left, right, stiffness in edges:
        if not isinstance(left, int) or not isinstance(right, int) or not 0 <= left < n_channels or not 0 <= right < n_channels or left == right:
            raise ValueError("Edge endpoints must be distinct valid nodes")
        if not np.isfinite(stiffness) or stiffness <= 0:
            raise ValueError("Edge stiffness must be positive finite")
        laplacian[left, left] += stiffness
        laplacian[right, right] += stiffness
        laplacian[left, right] -= stiffness
        laplacian[right, left] -= stiffness
    return laplacian


def mechanical_penalty(displacements: np.ndarray, laplacian: np.ndarray) -> float:
    """0.5 sum_t,d D[t,:,d]^T L D[t,:,d], with D [knots,channels,dimensions]."""
    d = np.asarray(displacements, dtype=np.float64)
    k = np.asarray(laplacian, dtype=np.float64)
    if d.ndim != 3 or k.shape != (d.shape[1], d.shape[1]) or not np.all(np.isfinite(d)) or not np.all(np.isfinite(k)):
        raise ValueError("Finite displacement and stiffness arrays of matching shape required")
    if not np.allclose(k, k.T, atol=1e-12, rtol=0) or np.linalg.eigvalsh(k).min() < -1e-10:
        raise ValueError("Stiffness must be symmetric positive semidefinite")
    return float(0.5 * np.einsum("tcd,ce,ted->", d, k, d))


def temporal_acceleration_penalty(displacements: np.ndarray, knot_times_seconds: np.ndarray) -> float:
    """Integrated squared acceleration on an arbitrary strictly increasing knot grid."""
    d = np.asarray(displacements, dtype=np.float64)
    times = np.asarray(knot_times_seconds, dtype=np.float64)
    if d.ndim != 3 or times.shape != (d.shape[0],) or len(times) < 3 or not np.all(np.isfinite(d)) or not np.all(np.isfinite(times)):
        raise ValueError("At least 3 finite displacement knots and matching times required")
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError("Knot times must increase strictly")
    velocity = np.diff(d, axis=0) / dt[:, None, None]
    midpoint_dt = 0.5 * (dt[:-1] + dt[1:])
    acceleration = np.diff(velocity, axis=0) / midpoint_dt[:, None, None]
    return float(0.5 * np.sum(midpoint_dt[:, None, None] * acceleration ** 2))


def project_group_relative_displacements(displacements: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Remove each group's mean displacement at each knot as an explicit gauge choice."""
    d = np.array(displacements, dtype=np.float64, copy=True)
    groups = np.asarray(group_ids)
    if d.ndim != 3 or groups.shape != (d.shape[1],) or not np.all(np.isfinite(d)) or not np.issubdtype(groups.dtype, np.integer):
        raise ValueError("Expected finite [knots,channels,dimensions] and integer group IDs")
    for group in np.unique(groups):
        selected = groups == group
        d[:, selected, :] -= d[:, selected, :].mean(axis=1, keepdims=True)
    return d
