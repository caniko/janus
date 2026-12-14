"""Provisional waveform strata of a fitted train, not a new waveform fit."""
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.cluster.hierarchy import linkage, to_tree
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


def _windows(block, times, radius):
    t = times[:, None] + np.arange(-radius, radius+1)
    j = np.floor(t).astype(int)
    f = (t-j)[:, :, None]
    v = ((1-f)*block.raw[j] + f*block.raw[j+1])*block.gain_uv + block.offset_uv
    return v - np.median(v, axis=2, keepdims=True)


def _partition(block, events):
    # Average three samples around the continuous center. Remove the common
    # voltage before normalizing, so a change of gain alone is not a split.
    times = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
    # A recurrent collision or attenuated burst can form a second mode.
    # Require repeated refractory conflicts that the split actually separates.
    short = np.diff(times) < .001*block.clock.rate_hz
    if short.sum() < 2:
        return None
    x = _windows(block, times, 1).mean(axis=1)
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


def _directions(block, times):
    # +/- 0.27 ms: include the leading and trailing lobes, not the next burst.
    radius = max(1, round(.00027*block.clock.rate_hz))
    x = _windows(block, times, radius).reshape(len(times), -1)
    norm = np.linalg.norm(x, axis=1)
    return np.divide(x, norm[:, None], out=x, where=norm[:, None] > 0)


def _replicated(x, folds, groups):
    """Check proposed labels against prototypes from the opposite time half.

    The tree sees both halves. This is a stability screen, not held-out inference.
    """
    means = []
    for group in groups:
        halves = [group[folds[group] == side] for side in (0, 1)]
        if min(map(len, halves)) < 4:
            return False
        pair = np.stack([x[ix].mean(axis=0) for ix in halves])
        if pair[0] @ pair[1] <= .85*np.prod(np.linalg.norm(pair, axis=1)):
            return False
        means.append(pair)
    a, b = (x[ix].mean(axis=0) for ix in groups)
    # Demand at least 0.4 separation on the unit sphere. A smooth gain
    # change or attenuation alone is not a distinct waveform.
    if a @ b > .92*np.linalg.norm(a)*np.linalg.norm(b):
        return False
    for side in (0, 1):
        train = [ix[folds[ix] == side] for ix in groups]
        pooled = x[np.concatenate(train)].mean(axis=0)
        gain = 0.
        for i, group in enumerate(groups):
            test = x[group[folds[group] == 1-side]]
            own, other = means[i][side], means[1-i][side]
            margin = (test - .5*(own+other)) @ (own-other)
            if np.mean(margin > 0) < .7:
                return False
            gain += np.sum((test-pooled)**2) - np.sum((test-own)**2)
        if gain <= 0:
            return False
    return True


def _waveform_modes(block, times, alone):
    """Bound Ward's quadratic workspace and the depth of the identity tree."""
    if len(times) > 1024 or np.count_nonzero(alone) < 2*MIN_SUPPORT:
        return None
    x = _directions(block, times)
    folds = (np.arange(len(times)) >= len(times)//2).astype(int)
    # Do not train and test on overlapping voltage at the fold boundary.
    radius = max(1, round(.00027*block.clock.rate_hz))
    cut = len(times)//2
    folds[cut:np.searchsorted(times, times[cut-1]+2*radius+2)] = -1
    labels = np.zeros(len(x), dtype=int)
    leaves = 0

    def visit(node, indices, depth):
        nonlocal leaves
        if depth < 3 and node.count >= MIN_SUPPORT:
            groups = [np.asarray(child.pre_order()) for child in (node.left, node.right)]
            if min(np.count_nonzero(alone[ix]) for ix in groups) >= 2 and _replicated(x, folds, groups):
                for child, ix in zip((node.left, node.right), groups):
                    visit(child, ix, depth+1)
                return
        labels[indices] = leaves
        leaves += 1

    visit(to_tree(linkage(x, method='ward')), np.arange(len(times)), 0)
    return labels if leaves > 1 else None


def _contested(times, origin, rejected, tolerance):
    # One competing neighborhood may just supply the other half of a
    # recurring overlap. Require repeated losses from two independent origins.
    rivals = 0
    for group, ticks in rejected.items():
        if group == origin:
            continue
        left = np.searchsorted(ticks, times-tolerance)
        right = np.searchsorted(ticks, times+tolerance, side='right')
        if np.count_nonzero(right > left) >= 8:
            rivals += 1
            if rivals == 2:
                return True
    return False


def _relabel(event, target, versions, children):
    source, shape = versions[event.key]
    version = f'origin:{source.unit_id}:{source.template_version}'
    if (target, version) not in versions:
        unit = replace(source, unit_id=target, template_version=version)
        versions[unit.key] = unit, shape
        children.append((unit, shape))
    return replace(event, unit_id=target, template_version=version)


def _resolve_rivals(block, result, targets, assignments, versions, children):
    """Relabel an existing winner, never insert a rejected seed or move a fit."""
    times = np.array([e.sample_index+e.fractional_offset for e in result.events])
    tolerance = .0002*block.clock.rate_hz
    refractory = .001*block.clock.rate_hz
    proposals = []
    for seed in result.rejected:
        if seed.unit_id not in targets:
            continue
        t = seed.sample_index
        j = np.searchsorted(times, t)
        i = min(range(max(0, j-1), min(len(times), j+1)), key=lambda a: abs(times[a]-t))
        if abs(times[i]-t) > tolerance:
            continue
        winner = result.events[i]
        if winner.unit_id == seed.unit_id:
            continue
        x = _directions(block, np.array([t-block.start]))[0]
        for key, means, train, audit in targets[seed.unit_id]:
            score = float(np.min(means @ x))
            if score < .85:
                continue
            left = np.searchsorted(train, times[i]-block.start-refractory)
            if left < len(train) and train[left] <= times[i]-block.start+refractory:
                continue
            proposals.append((-score, i, key, seed.event_id, audit))

    # Resolve competing claims once against frozen prototypes, strongest first.
    claimed = set()
    occupied = defaultdict(list)
    for neg_score, i, key, seed_id, audit in sorted(proposals, key=lambda p:p[:4]):
        if i in claimed or any(abs(times[i]-t) <= refractory for t in occupied[key]):
            continue
        claimed.add(i)
        occupied[key].append(times[i])
        winner = result.events[i]
        assignments[winner.event_id] = _relabel(winner, key, versions, children)
        audit.setdefault('reassigned', []).append(dict(event=winner.event_id, seed=seed_id,
            origin=winner.unit_id, target=key, min_cosine=-neg_score))


def _cross_origin(block, events, origins, owners, assignments, versions, children):
    """Find replicated directions among winners from independent proposal groups.

    Compare at nearby lags, but never move a fitted time or combine voltages.
    A claim needs eight distinct wins from each of two *other* groups.
    A previous cross-group reassignment cannot vote for either origin.
    """
    rate = block.clock.rate_hz
    radius = max(1, round(.00033*rate))
    lag = max(1, round(.00027*rate))
    times = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
    labels = [assignments.get(e.event_id, e).unit_id for e in events]
    trains = defaultdict(list)
    valid = np.flatnonzero((times >= radius+lag) & (times < len(block.raw)-radius-lag-1))
    for i in valid:
        trains[labels[i]].append(i)
    anchors = []
    for key, ix in trains.items():
        if len(ix) < 16:
            continue
        x = _windows(block, times[ix], radius).reshape(len(ix), -1)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        np.divide(x, norms, out=x, where=norms > 0)
        means = np.stack([half.mean(axis=0) for half in np.array_split(x, 2)])
        strength = np.linalg.norm(means, axis=1)
        if strength.min() < .85:
            continue
        means /= strength[:, None]
        if means[0] @ means[1] >= .95:
            anchors.append((-strength.min(), key, means))
    if not anchors:
        return

    # Bound the sliding windows and score matrix, retaining only strong claims.
    anchors.sort(key=lambda row: row[:2])
    bank = np.concatenate([a[2] for a in anchors]).T
    claims = defaultdict(list)
    for start in range(0, len(valid), 512):
        ix = valid[start:start+512]
        windows = _windows(block, times[ix], radius+lag)
        best = np.zeros((len(ix), len(anchors)))
        for offset in range(2*lag+1):
            x = windows[:, offset:offset+2*radius+1].reshape(len(ix), -1)
            norm = np.linalg.norm(x, axis=1, keepdims=True)
            scores = (x @ bank).reshape(len(ix), -1, 2).min(axis=2)
            np.divide(scores, norm, out=scores, where=norm > 0)
            np.maximum(best, scores, out=best)
        for i, j in zip(*np.nonzero(best >= .80)):
            claims[j].append((-best[i, j], ix[i]))

    claimed = np.zeros(len(events), bool)
    refractory = .001*rate
    for j, (_, anchor, _) in enumerate(anchors):
        if len(claims[j]) < 24:
            continue
        taken = claimed.copy()
        chosen = []
        for neg_score, i in sorted(claims[j]):
            if not taken[i]:
                chosen.append((i, -float(neg_score)))
                left = np.searchsorted(times, times[i]-refractory)
                right = np.searchsorted(times, times[i]+refractory, side='right')
                taken[left:right] = True
        group = origins[anchor]
        counts = defaultdict(int)
        own = 0
        for i, _ in chosen:
            origin = origins[events[i].unit_id]
            if origin == origins[labels[i]]:
                counts[origin] += 1
                own += labels[i] == anchor
        if own < 8 or sum(n >= 8 for g, n in counts.items() if g != group) < 2:
            continue
        target = f'{anchor}:consensus'
        moves = []
        for i, score in chosen:
            claimed[i] = True
            e = events[i]
            assignments[e.event_id] = _relabel(e, target, versions, children)
            moves.append(dict(event=e.event_id, origin=e.unit_id, previous=labels[i],
                              target=target, min_cosine=score))
        owners[anchor].diagnostics.append(dict(kind='spatial_modes', parent=anchor,
            children=[target], identity='unresolved', reassigned=moves))


def split_footprints(block, discoveries, units, coefficients, result, *, waveform=False):
    """Preserve seed IDs, parent bank and fitted voltage; stratify only replicated cross-support."""
    by_unit = defaultdict(list)
    for event in result.events:
        by_unit[event.unit_id].append(event)
    owners = {u.unit_id:r for r in discoveries for u in r.units}
    origins = {u.unit_id:i for i, r in enumerate(discoveries) for u in r.units}
    rejected = defaultdict(list)
    targets = defaultdict(list)
    if waveform:
        for e in result.rejected:
            rejected[origins[e.unit_id]].append(e.sample_index-block.start)
        rejected = {group: np.sort(ticks) for group, ticks in rejected.items()}
    tolerance = .0002*block.clock.rate_hz
    assignments = {}
    children = []
    isolated = None
    versions = {u.key:(u,c) for u,c in zip(units,coefficients,strict=True)}
    for u, c in zip(units, coefficients, strict=True):
        events = by_unit[u.unit_id]
        if u.template_version != 'cross-support-1' or len(events) < 2*MIN_SUPPORT:
            continue
        split = _partition(block, events)
        times = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
        if isolated is None:
            t = [e.sample_index+e.fractional_offset for e in result.events]
            close = np.diff(t) <= tolerance
            alone = ~(np.r_[False,close] | np.r_[close,False])
            isolated = {e.event_id for e,ok in zip(result.events,alone,strict=True) if ok}
        independent = np.array([e.event_id in isolated for e in events])
        if split is not None:
            support = np.bincount(split[0][independent], minlength=2)
            if support.min() < MIN_SUPPORT:
                split = None
            else:
                split[1]['isolated_support'] = support.tolist()
        spatial, audit = split if split is not None else (np.zeros(len(events), dtype=int), {})
        ids = []
        labels = np.empty_like(spatial)
        for i in np.unique(spatial):
            key = f'{u.unit_id}:spatial:{i}' if split is not None else u.unit_id
            ix = np.flatnonzero(spatial == i)
            modes = None
            if waveform and _contested(times[ix], origins[u.unit_id], rejected, tolerance):
                modes = _waveform_modes(block, times[ix], independent[ix])
            if modes is None:
                labels[ix] = len(ids)
                ids.append(key)
            else:
                labels[ix] = len(ids) + modes
                ids.extend(f'{key}:waveform:{j}' for j in range(modes.max()+1))
                counts = np.bincount(modes)
                audit.setdefault('waveform_support', {})[key] = counts.tolist()
                # Only a recurrent majority can compete for identity at a
                # rejected seed. Both temporal halves must support the call.
                if counts.max() > len(ix)/2:
                    mode = counts.argmax()
                    train = times[ix[modes == mode]]
                    x = _directions(block, train)
                    means = np.stack([part.mean(axis=0) for part in np.array_split(x, 2)])
                    norms = np.linalg.norm(means, axis=1)
                    if norms.min() >= .8:
                        target = ids[labels[ix[modes == mode][0]]]
                        targets[u.unit_id].append((target, means/norms[:, None], times, audit))
        if len(ids) == 1:
            continue
        audit.update(kind='spatial_modes', parent=u.unit_id, children=ids, identity='unresolved')
        for key in ids:
            origins[key] = origins[u.unit_id]
            owners[key] = owners[u.unit_id]
        owners[u.unit_id].diagnostics.append(audit)
        # A spatial stratum is not a new waveform: retain the exact calibrated
        # version used to score each event, including any temporal modulation.
        for label,key in enumerate(ids):
            for version in sorted({e.key for e,j in zip(events,labels,strict=True) if j==label}):
                parent,shape = versions[version]
                children.append((replace(parent,unit_id=key),shape))
        for event, label in zip(events, labels, strict=True):
            assignments[event.event_id] = replace(event, unit_id=ids[label])
    if targets:
        _resolve_rivals(block, result, targets, assignments, versions, children)
    if waveform and len(discoveries) >= 3 and result.events:
        _cross_origin(block, result.events, origins, owners, assignments, versions, children)
    if not children:
        return result
    for unit, c in children:
        units.append(unit)
        coefficients.append(c)
    return replace(result, events=tuple(assignments.get(e.event_id, e) for e in result.events))
