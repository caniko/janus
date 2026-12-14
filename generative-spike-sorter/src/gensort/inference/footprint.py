"""Provisional spatial strata of a fitted train, not a new waveform fit."""
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp

from . import MIN_SUPPORT
from .native import pca


def _contrast(train, test):
    """Two Gaussian modes vs one on up to three retained training PCs, in nats."""
    basis = pca(train)
    if basis is None:
        return None
    z = basis['features'][:, :3]
    y = np.linalg.solve(basis['factor'][:3, :3], ((test-basis['mean']) @ basis['basis'][:, :3]).T).T
    eye = np.eye(z.shape[1])
    # Deterministic median bisection; variance floor in whitened PC units.
    side = z[:, 0] > np.median(z[:, 0])
    weights = np.column_stack((~side, side)).astype(float)
    if not side.any():
        return None

    def density(x):
        diff = x[:, None] - means
        return log_mass - .5*np.einsum('nki,kij,nkj->nk', diff, precision, diff)

    for _ in range(32):
        count = weights.sum(axis=0)
        if count.min() < 1:
            return None
        means = weights.T @ z / count[:, None]
        d = z[:, None] - means
        cov = np.einsum('nki,nk,nkj->kij', d, weights, d)/count[:, None, None] + .01*eye
        precision = np.linalg.solve(cov, np.broadcast_to(eye, cov.shape))
        log_mass = np.log(count/len(z)) - .5*np.linalg.slogdet(cov)[1]
        scores = density(z)
        weights = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
    # The single component has sample covariance I in the training coordinates.
    variance = (len(z)-1)/len(z) + .01
    single = -.5*(np.sum(y*y, axis=1)/variance + z.shape[1]*np.log(variance))
    scores = density(y)
    return float((logsumexp(scores, axis=1)-single).sum()), scores.argmax(axis=1)


def _partition(block, events):
    # Average three samples around the continuous center. Remove the common
    # voltage before normalizing, so a change of gain alone is not a split.
    times = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
    # A recurrent collision or attenuated burst can form a second mode.
    # Require repeated refractory conflicts that the split actually separates.
    short = np.diff(times) < .001*block.clock.rate_hz
    if short.sum() < 2:
        return None
    t = times[:, None] + np.arange(-1, 2)
    j = np.floor(t).astype(int)
    f = (t-j)[:, :, None]
    v = ((1-f)*block.raw[j] + f*block.raw[j+1])*block.gain_uv + block.offset_uv
    v -= np.median(v, axis=2, keepdims=True)
    x = v.mean(axis=1)
    norm = np.linalg.norm(x, axis=1)
    if not norm.all():
        return None
    x /= norm[:, None]
    # Cross-predict contiguous equal-count halves, excluding intersecting windows.
    cut = len(times)//2
    right = np.searchsorted(times, times[cut-1]+4)
    if min(cut, len(times)-right) < MIN_SUPPORT:
        return None
    gains = []
    for a, b in ((x[:cut], x[right:]), (x[right:], x[:cut])):
        trial = _contrast(a, b)
        if trial is None or trial[0] <= 0:
            return None
        gains.append(trial[0])
    # One weight, three means and six covariance parameters beyond the null.
    charge = 5*np.log(len(x))
    if sum(gains) <= charge:
        return None
    full = _contrast(x, x)
    if full is None or full[0] <= charge:
        return None
    labels = full[1]
    counts = np.bincount(labels, minlength=2)
    conflicts = int(np.count_nonzero(short & (labels[1:] != labels[:-1])))
    if counts.min() < MIN_SUPPORT or conflicts < 2:
        return None
    if any(np.bincount(y, minlength=2).min() < 8 for y in (labels[:cut], labels[right:])):
        return None
    return labels, dict(cross_gain_nats=gains, charge_nats=float(charge), support=counts.tolist(),
                        separated_sub_ms=conflicts, remaining_sub_ms=int(short.sum())-conflicts)


def split_footprints(block, discoveries, units, coefficients, result):
    """Preserve seed IDs, parent bank and fitted voltage; stratify only replicated cross-support."""
    by_unit = defaultdict(list)
    for event in result.events:
        by_unit[event.unit_id].append(event)
    owners = {u.unit_id:r for r in discoveries for u in r.units}
    assignments = {}
    children = []
    isolated = None
    versions = {u.key:(u,c) for u,c in zip(units,coefficients,strict=True)}
    for u, c in zip(units, coefficients, strict=True):
        events = by_unit[u.unit_id]
        if u.template_version != 'cross-support-1' or len(events) < 2*MIN_SUPPORT:
            continue
        split = _partition(block, events)
        if split is None:
            continue
        labels, audit = split
        # Do not let a repeatedly coincident second train supply the support
        # for a child. Require independent examples outside +/-0.2 ms too.
        if isolated is None:
            t = [e.sample_index+e.fractional_offset for e in result.events]
            close = np.diff(t) <= .0002*block.clock.rate_hz
            alone = ~(np.r_[False,close] | np.r_[close,False])
            isolated = {e.event_id for e,ok in zip(result.events,alone,strict=True) if ok}
        support = np.bincount(labels[[e.event_id in isolated for e in events]], minlength=2)
        if support.min() < MIN_SUPPORT:
            continue
        audit['isolated_support'] = support.tolist()
        ids = [f'{u.unit_id}:spatial:{i}' for i in range(2)]
        owners[u.unit_id].diagnostics.append(dict(kind='spatial_modes', parent=u.unit_id,
            children=ids, identity='unresolved', **audit))
        # A spatial stratum is not a new waveform: retain the exact calibrated
        # version used to score each event, including any temporal modulation.
        for label,key in enumerate(ids):
            for version in sorted({e.key for e,j in zip(events,labels,strict=True) if j==label}):
                parent,shape = versions[version]
                children.append((replace(parent,unit_id=key),shape))
        for event, label in zip(events, labels, strict=True):
            assignments[event.event_id] = replace(event, unit_id=ids[label])
    if not children:
        return result
    for unit, c in children:
        units.append(unit)
        coefficients.append(c)
    return replace(result, events=tuple(assignments.get(e.event_id, e) for e in result.events))
