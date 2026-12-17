"""Cross-fitted identity and duplicate decisions on fitted spike trains."""
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage, to_tree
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

    # Compete per event first. Choose a compatible set jointly, so a strong
    # central proposal cannot preempt two better-supported flanking events.
    by_target = defaultdict(dict)
    scores = {}
    for neg_score, i, key, seed_id, audit in sorted(proposals, key=lambda p:p[:4]):
        if i not in scores:
            scores[i] = -neg_score
            by_target[key][i] = seed_id, audit
    for key, candidates in by_target.items():
        indices = np.array(sorted(candidates))
        for i in _compatible(times, indices, scores, refractory):
            seed_id, audit = candidates[i]
            winner = result.events[i]
            assignments[winner.event_id] = _relabel(winner, key, versions, children)
            audit.setdefault('reassigned', []).append(dict(event=winner.event_id, seed=seed_id,
                origin=winner.unit_id, target=key, min_cosine=scores[i]))


def _compatible(times, indices, weight, refractory):
    """Maximum total evidence subject to the refractory interval (interval DP)."""
    t = times[indices]
    prev = np.searchsorted(t, t-refractory)
    best = np.zeros(len(t)+1)
    take = np.zeros(len(t), bool)
    for j, i in enumerate(indices):
        trial = best[prev[j]] + weight[i]
        take[j] = trial > best[j]
        best[j+1] = max(best[j], trial)
    chosen = []
    j = len(t)
    while j:
        j -= 1
        if take[j]:
            chosen.append(indices[j])
            j = prev[j]
    return np.asarray(chosen[::-1], dtype=int)


def _modes(x, train):
    """At most two independently recurring directions at one signed peak."""
    split = to_tree(linkage(x[train], method='ward'))
    parts = [train[child.pre_order()] for child in (split.left, split.right)]
    if min(map(len, parts)) >= 8:
        a, b = (x[ix].mean(axis=0) for ix in parts)
        if a @ b < .85*np.linalg.norm(a)*np.linalg.norm(b):
            return parts
    return [train]


def _templates(x, support):
    """Match independently learned modes across nonoverlapping time folds."""
    a, b = (_modes(x, part) for part in support)
    if len(a) == len(b) == 2:
        def means(parts):
            m = np.stack([x[ix].mean(axis=0) for ix in parts])
            return m / np.linalg.norm(m, axis=1, keepdims=True)
        similarity = means(a) @ means(b).T
        if similarity.trace() < similarity[::-1].trace():
            b.reverse()
            similarity = similarity[:, ::-1]
        if np.min(similarity.diagonal()) >= .9:
            return list(zip(a, b, strict=True))
    return [support]


def _align(windows, times, radius):
    """Interpolate the signed extremum without moving the fitted clock."""
    n, _, channels = windows.shape
    row = np.arange(n)
    core = windows[:, radius+1:-radius-1]
    sample, contact = np.divmod(abs(core).reshape(n, -1).argmax(axis=1), channels)
    peak = sample+radius+1
    center = windows[row, peak, contact]
    site = np.sign(center)*(contact+1)
    left = windows[row, peak-1, contact]
    right = windows[row, peak+1, contact]
    curve = left+right-2*center
    shift = np.divide(.5*(left-right), curve, out=np.zeros(n), where=curve != 0).clip(-.5, .5)
    lag = peak-(windows.shape[1]//2)+shift+np.rint(times)-times
    grid = np.arange(-radius, radius+1)
    j = peak[:, None]+grid
    wave = windows[row[:, None], j]
    neighbor = windows[row[:, None], j+np.sign(shift).astype(int)[:, None]]
    wave += abs(shift)[:, None, None]*(neighbor-wave)
    power = np.square(wave).sum(axis=2)
    energy = power.sum(axis=1)
    centroid = np.divide(power @ grid, energy, out=np.zeros(n), where=energy > 0)
    front = np.square(np.diff(wave, axis=1)).sum(axis=2).argmax(axis=1)-radius+1
    wave -= np.median(wave, axis=2, keepdims=True)
    x = wave.reshape(n, -1)
    lengths = np.linalg.norm(x, axis=1)
    np.divide(x, lengths[:, None], out=x, where=lengths[:, None] > 0)
    return site, lag, centroid, front, lengths, x


def _ownership(block, times, radius, refractory):
    """Compete at the dominant signed contact, not at a proposal's group.

    All origins share a dictionary at each physical peak. Train only on
    windows disjoint from the other fold, including the interpolation halo.
    """
    n = len(times)
    pad = 2*radius+1
    ticks = np.rint(times).astype(int)
    site, lag, centroid, front, lengths = np.empty((5, n))
    x = np.empty((n, (2*radius+1)*len(block.channel_ids)))
    for start in range(0, n, 512):
        part = slice(start, start+512)
        grid = ticks[part, None]+np.arange(-pad, pad+1)
        windows = block.raw[grid]*block.gain_uv+block.offset_uv
        site[part], lag[part], centroid[part], front[part], lengths[part], x[part] = (
            _align(windows, times[part], radius))
    proximity = 1/(1+abs(lag))
    weight = np.empty(n)
    for channel in np.unique(site):
        ix = np.flatnonzero((site == channel) & (lengths > 0))
        if len(ix) < 24:
            continue
        clean = _compatible(times, ix, proximity, refractory)
        if len(clean) < 24:
            continue
        split = times[clean[len(clean)//2]]
        margin = 2*pad+1
        support = [clean[times[clean] < split-margin], clean[times[clean] >= split+margin]]
        if min(map(len, support)) < 8:
            continue
        # Bound quadratic clustering work on long recordings.
        support = [s[np.linspace(0, len(s)-1, 512, dtype=int)] if len(s)>512 else s for s in support]
        modes = _templates(x, support)
        gains = np.zeros((len(ix), len(modes)))
        offsets = np.zeros_like(gains)
        for mode, pair in enumerate(modes):
            means = np.stack([x[train].mean(axis=0) for train in pair])
            strength = np.linalg.norm(means, axis=1)
            if not strength.all() or means[0] @ means[1] < .9*strength.prod():
                continue
            for fold, train in enumerate(pair):
                held = (times[ix] >= split) if fold == 0 else (times[ix] < split)
                test = ix[held]
                # Reduction in residual energy relative to the no-spike
                # explanation, with bounded gain on the training scale.
                scale = np.median(lengths[train])/lengths[test]
                cosine = x[test] @ means[fold]/strength[fold]
                gain = np.clip(cosine/scale, .25, 4.)*scale
                gains[held, mode] = gain*(2*cosine-gain)
                # For propagating pulses the largest contact can peak well
                # after onset. Prefer the fitted winner near the common front.
                offset = np.median(centroid[train])
                if offset < -.5:
                    offset = np.median(front[train])
                offsets[held, mode] = abs(lag[test]+offset)
        best = gains.argmax(axis=1)
        for mode in range(len(modes)):
            eligible = (best == mode) & (gains[:, mode] >= .36)
            weight[ix] = gains[:, mode]/(1+offsets[:, mode])
            chosen = _compatible(times, ix[eligible], weight, refractory)
            if len(chosen) >= 24:
                yield int(channel), mode, chosen, gains[np.searchsorted(ix, chosen), mode], lengths[chosen]


def _supported(block, centers, left, right):
    """Whole windows only, including interpolation samples."""
    valid = (centers >= left) & (centers < len(block.raw)-right)
    if not block.valid.all():
        bad = np.flatnonzero(~block.valid.all(axis=1))
        valid &= np.searchsorted(bad, centers-left) == np.searchsorted(bad, centers+right+1)
    return valid


def _cross_origin(block, events, origins, owners, assignments, versions, children, lineage):
    """A cross-group reassignment cannot vote for either origin."""
    rate = block.clock.rate_hz
    radius = max(1, round(.0004*rate))
    pad = 2*radius+1
    times = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
    ticks = np.rint(times).astype(int)
    valid = np.flatnonzero(_supported(block, ticks, pad, pad))
    if len(valid) < 24:
        return {}
    consensuses = {}
    labels = [assignments.get(e.event_id, e).unit_id for e in events]
    for site, mode, winners, gains, norms in _ownership(block, times[valid], radius, .001*rate):
        chosen = valid[winners]
        counts, independent = Counter(), Counter()
        strata = defaultdict(lambda: defaultdict(list))
        for i, norm in zip(chosen, norms, strict=True):
            origin = origins[events[i].unit_id]
            if origin == origins[labels[i]]:
                counts[origin] += 1
                independent[labels[i]] += 1
                # Rivals may share a proposal group without sharing a parent.
                child = lineage.get(labels[i])
                if child is not None and child[0] == events[i].unit_id:
                    strata[child[0]][labels[i]].append(norm)
        cross = sum(n >= 8 for n in counts.values()) >= 3
        siblings = set()
        for parent, modes in strata.items():
            strong = {k: np.median(v) for k, v in modes.items() if len(v) >= 8}
            spatial = {lineage[k][1] for k in strong}
            if len(spatial) >= 2 or (len(strong) >= 2 and max(strong.values()) >= 2*min(strong.values())):
                siblings.add(parent)
        # Without independent cross-group support, a sibling decision has
        # no authority over a second parent at the same signed peak.
        for parent in ([None] if cross else sorted(siblings)):
            votes = independent if cross else {k: len(v) for k, v in strata[parent].items()}
            anchor = min(votes, key=lambda k: (-votes[k], k))
            target = f'{anchor}:peak:{site}:{mode}:consensus'
            consensuses[target] = anchor, parent
            moves = []
            for i, score in zip(chosen, gains, strict=True):
                e = events[i]
                if not cross and (e.unit_id != parent or labels[i] not in votes):
                    continue
                assignments[e.event_id] = _relabel(e, target, versions, children)
                moves.append(dict(event=e.event_id, origin=e.unit_id, previous=labels[i],
                                  target=target, explained=float(score)))
            owners[anchor].diagnostics.append(dict(kind='spatial_modes', parent=anchor,
                children=[target], identity='unresolved', reassigned=moves))
    return consensuses


def _pair_loss(voltage, first, second, charge):
    """Compare two single spikes with their bounded positive superposition."""
    y = voltage.ravel()
    bank = np.stack((first.ravel(), second.ravel()))
    gram = bank @ bank.T
    dots = bank @ y
    energy = gram.diagonal()
    if not energy.all():
        return None
    amp = np.clip(dots/energy, .25, 4.)
    saved = amp*(2*dots-amp*energy)
    if np.isclose(saved[0], saved[1], rtol=1e-10, atol=0):
        return None  # Neither source owns a tie.
    # Two distinct directions can both have significant support even
    # when the lower gain bound makes a joint fit worse. Overrule the
    # original refinement only for aliases or an unsupported source.
    if saved.min() > charge and gram[0, 1] < .6*np.sqrt(energy.prod()):
        return None
    # Box-constrained least squares in two dimensions: either the
    # unconstrained solution or a stationary point on one of four edges.
    trial = np.linalg.lstsq(bank.T, y, rcond=None)[0]
    if np.all((trial >= .25) & (trial <= 4.)):
        joint = float(trial @ dots)
    else:
        joint = -np.inf
        for i in range(2):
            for bound in (.25, 4.):
                trial[i] = bound
                trial[1-i] = np.clip((dots[1-i]-bound*gram[0, 1])/energy[1-i], .25, 4.)
                joint = max(joint, float(trial @ (2*dots-gram @ trial)))
    best = int(saved.argmax())
    return best, float(saved[best]), float(joint-saved[best])


def _duplicates(block, events, origins, assignments):
    """Use only other, isolated voltage windows to judge an overlapping pair."""
    rate = block.clock.rate_hz
    times = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
    radius = max(1, round(.0004*rate))
    tolerance = .0003*rate
    halo = int(np.ceil(tolerance))+1
    width = radius+halo
    gap = np.diff(times)
    clear = gap > 2*width+2
    valid = _supported(block, np.floor(times).astype(int), width, width+1)
    alone = valid & np.r_[True, clear] & np.r_[clear, True]
    labels = [assignments.get(e.event_id, e).unit_id for e in events]
    trains = defaultdict(list)
    for i in np.flatnonzero(alone):
        trains[labels[i]].append(times[i])
    templates = {}
    rejected = {}
    pairs = (gap <= tolerance) & np.r_[True, clear[:-1]] & np.r_[clear[1:], True]
    for i in np.flatnonzero(pairs & valid[:-1] & valid[1:]):
        a, b = labels[i:i+2]
        if (origins[events[i].unit_id] == origins[events[i+1].unit_id]
                or min(len(trains[a]), len(trains[b])) < 8):
            continue
        for key in (a, b):
            if key not in templates:
                train = np.asarray(trains[key])
                if len(train) > 512:
                    train = train[np.linspace(0, len(train)-1, 512, dtype=int)]
                waves = _windows(block, train, width)
                template = np.median(waves, axis=0)
                noise = np.median(abs(waves-template))/.67448975
                templates[key] = template, noise
        first, sa = templates[a]
        second, sb = templates[b]
        # Evaluate both sources on the first event's continuous clock.
        delay = times[i+1]-times[i]
        j = int(np.ceil(delay))
        left = halo-j
        right = left+2*radius+1
        shifted = second[left:right]+(j-delay)*(second[left+1:right+1]-second[left:right])
        voltage = _windows(block, times[i:i+1], radius)[0]
        charge = 24*min(sa, sb)**2
        trial = _pair_loss(voltage, first[halo:-halo], shifted, charge)
        if trial is None:
            continue
        winner, saved, extra = trial
        # Abstain if neither single is explanatory. Retain two events
        # whenever the extra gain pays the same 12-nat charge as refinement.
        if saved < .8*np.sum(voltage**2) or extra > charge:
            continue
        loser = events[i+1-winner]
        rejected[loser.event_id] = events[i+winner].event_id
    return rejected


def _sibling(block, times, source, residents):
    """Score only against the opposite time fold of one direct sibling."""
    rate = block.clock.rate_hz
    a, b = times[source], times[residents]
    if len(b) < 18:
        return []
    # Compare the central 2 ms with the two 9 ms shoulders. Expect >=2
    # coincidences, observe <=20% of expectation, veto one-sided bursts.
    edges = np.array([-10., -1., 1., 10.]) * .001 * rate
    left, center, right = np.diff(np.searchsorted(b, a[:, None]+edges), axis=1).sum(axis=0)
    if (left+right < 18 or 45*center > left+right or
            (not center and max(left, right) >= 8 and max(left, right) >= 3*min(left, right))):
        return []
    radius = max(1, round(.00033*rate))
    indices = np.array(sorted(source+residents))
    t = times[indices]
    if not _supported(block, np.floor(t).astype(int), radius+1, radius+2).all():
        return []
    x = _windows(block, t, radius).reshape(len(t), -1)
    norm = np.linalg.norm(x, axis=1)
    if not norm.all():
        return []
    x /= norm[:, None]
    learn = np.isin(indices, residents)
    dt = t-b[len(b)//2]
    folds = [learn & (dt < -2*radius-4), learn & (dt >= 2*radius+4)]
    if min(f.sum() for f in folds) < 8:
        return []
    means = np.stack([np.median(x[f], axis=0) for f in folds])
    lengths = np.linalg.norm(means, axis=1)
    if not lengths.all() or means[0] @ means[1] < .9*lengths.prod():
        return []
    weight = np.empty(len(t))
    for template, test in zip(means/lengths[:, None], (dt >= 0, dt < 0)):
        weight[test] = np.maximum(0, x[test] @ template)**2
    chosen = _compatible(t, np.flatnonzero(weight >= .5), weight, .001*rate)
    added = indices[chosen[~learn[chosen]]]
    # Restoring all incumbents must not introduce a refractory conflict.
    if (not 8 <= len(added) < len(a) or 2*learn[chosen].sum() < len(b) or
            np.any(np.diff(np.sort(np.r_[b, times[added]])) < .001*rate)):
        return []
    return added


def _overlap(block, times, labels, groups, ids, radius, rows, main):
    """A repeated overlap must also predict from isolated partner calls."""
    tol = .0003*block.clock.rate_hz
    before = np.searchsorted(times, times[ids]-tol)
    after = np.searchsorted(times, times[ids]+tol, side='right')
    if not np.all(after-before == 2):
        return False
    other = before+(ids == before)
    partner = labels[other[0]]
    if partner == labels[ids[0]] or any(labels[i] != partner for i in other):
        return False
    gap = np.diff(times) > 2*radius+1
    alone = np.r_[True, gap] & np.r_[gap, True]
    samples = np.asarray(groups[partner])
    samples = times[samples[alone[samples]]]
    halo = radius+int(np.ceil(tol))
    samples = samples[_supported(block, np.floor(samples).astype(int), halo, halo+1)]
    if len(samples) < 4:
        return False
    if len(samples) > 512:
        samples = samples[np.linspace(0, len(samples)-1, 512, dtype=int)]
    template = np.median(_windows(block, samples, halo), axis=0)
    pos = (times[ids]-times[other])[:, None]+np.arange(2*radius+1)+halo-radius
    j = np.floor(pos).astype(int)
    frac = (pos-j)[:, :, None]
    aligned = ((1-frac)*template[j]+frac*template[np.minimum(j+1, 2*halo)]).reshape(rows.shape)
    fit = np.sum(rows*aligned, axis=1)
    return np.all(fit > np.maximum(.5, rows @ main)*np.linalg.norm(aligned, axis=1))


def _alternatives(block, times, indices, clear, labels, groups, radius, valid):
    """Separate one recurring weak shape without using gain as identity."""
    rate = block.clock.rate_hz
    ids = np.asarray(indices)
    t = times[ids]
    close = np.diff(t) <= .001*rate
    isolated = ~(np.r_[False, close] | np.r_[close, False])
    ids = ids[isolated & valid[ids]]
    if not 16 <= len(ids) <= 1024:
        # Bound quadratic clustering work on long trains.
        return []
    waves = _windows(block, times[ids], radius)
    x = waves.reshape(len(ids), -1)
    norm = np.linalg.norm(x, axis=1)
    if not norm.all():
        return []
    unit = x/norm[:, None]
    # Disjoint windows. Interleave to test local recurrence even during drift.
    even = np.arange(len(ids)) % 2 == 0
    centers = np.stack([np.median(unit[f], axis=0) for f in (even, ~even)])
    lengths = np.linalg.norm(centers, axis=1)
    if not lengths.all() or centers[0] @ centers[1] < .9*lengths.prod():
        return []
    centers /= lengths[:, None]
    strength = np.linalg.norm(centers.reshape(2, *waves.shape[1:]), axis=1)
    shared = np.all(strength >= .75*strength.max(axis=1, keepdims=True), axis=0)
    if shared.sum() < 2:
        return []
    mask = np.tile(shared, waves.shape[1])
    local = x[:, mask]
    local_norm = np.linalg.norm(local, axis=1)
    weak = np.zeros(len(ids), bool)
    for center, train in zip(centers, (even, ~even)):
        pulse = center[mask]
        pulse /= np.linalg.norm(pulse)
        projection = local @ pulse
        typical = np.median(projection[train])
        if typical <= 0:
            return []
        weak |= ~train & (projection < typical/np.sqrt(2)) & (projection < .85*local_norm)
    candidates = np.flatnonzero(weak)
    if len(candidates) < 4 or len(candidates)*2 >= len(ids):
        return []
    # Complete linkage prevents chains. Every member must beat the parent
    # against the other members alone, not just against its own centroid.
    for y in (unit, local):
        if y is local:
            if not local_norm.all():
                continue
            y = local/local_norm[:, None]
        main = y[~weak].sum(axis=0)
        length = np.linalg.norm(main)
        if not length:
            continue
        main /= length
        modes, overlaps = [], []
        tree = linkage(y[candidates], method='complete', metric='cosine')
        clusters = fcluster(tree, .5, criterion='distance')
        for group in np.unique(clusters):
            ix = candidates[clusters == group]
            if len(ix) < 3:
                continue
            # Never accept a burst as repeated support.
            if np.any(np.diff(times[ids[ix]]) <= .010*rate):
                continue
            rows = y[ix]
            total = rows.sum(axis=0)
            if main @ total > .8*np.linalg.norm(total):
                continue
            peers = total-rows
            fit = np.sum(rows*peers, axis=1)/np.linalg.norm(peers, axis=1)
            if np.all((fit >= .6) & (fit > rows @ main)):
                selected = ids[ix]
                if len(ix) >= 4 and clear[selected].all():
                    modes.append(selected)
                elif y is unit and _overlap(block, times, labels, groups, selected, radius, rows, main):
                    overlaps.append(selected)
        # One independent alternative, not a chain or a field partition.
        # A co-firing partner never establishes a new identity on its own.
        if len(modes) != 1 or len(overlaps) > 1:
            continue
        if overlaps and len(overlaps[0]) >= len(modes[0]):
            continue
        if 2*sum(map(len, modes+overlaps)) > len(candidates):
            return [('recurring', modes[0])] + [('overlap', ix) for ix in overlaps]
    return []


def _correct_ownership(block, events, assignments, lineage, consensuses, versions, children):
    """One pass over surviving assignments. No corrected event supplies a vote."""
    if len(events) < 16:
        return
    times = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
    near = np.diff(times) <= .0003*block.clock.rate_hz
    clear = ~(np.r_[False, near] | np.r_[near, False])
    radius = max(1, round(.00033*block.clock.rate_hz))
    valid = _supported(block, np.floor(times).astype(int), radius, radius+1)
    labels = [assignments.get(e.event_id, e).unit_id for e in events]
    groups, peaks = defaultdict(list), defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    for target, (anchor, parent) in consensuses.items():
        if target in groups:
            peaks[anchor].append((target, parent))

    def relabel(indices, target):
        for i in indices:
            e = events[i]
            assignments[e.event_id] = _relabel(e, target, versions, children)

    for label, ids in groups.items():
        if label in consensuses or len(ids) < 8:
            continue
        root = lineage[label][0] if label in lineage else label
        if any(events[i].unit_id != root for i in ids):
            continue
        if label not in peaks:
            for kind, selected in _alternatives(block, times, ids, clear, labels, groups, radius, valid):
                relabel(selected, f'{label}:{kind}')
        elif len(peaks[label]) == 1:
            target, parent = peaks[label][0]
            # A cross-group consensus has no single parent, even if duplicate
            # removal left only one parent's events in the surviving train.
            if parent == root:
                relabel(_sibling(block, times, ids, groups[target]), target)


def split_footprints(block, discoveries, units, coefficients, result, *, waveform=False):
    """Keep the original calibration on relabeling; account for duplicate rejections."""
    by_unit = defaultdict(list)
    for event in result.events:
        by_unit[event.unit_id].append(event)
    owners = {u.unit_id:r for r in discoveries for u in r.units}
    origins = {u.unit_id:i for i, r in enumerate(discoveries) for u in r.units}
    lineage = {}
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
            first_child = len(ids)
            ix = np.flatnonzero(spatial == i)
            modes = None
            if waveform and _contested(times[ix], origins[u.unit_id], rejected, tolerance):
                modes = _waveform_modes(block, times[ix], independent[ix])
            if modes is None:
                labels[ix] = first_child
                ids.append(key)
            else:
                labels[ix] = first_child + modes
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
            for j in range(first_child, len(ids)):
                lineage[ids[j]] = u.unit_id, i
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
    duplicates = {}
    if waveform and len(discoveries) >= 2 and result.events:
        consensuses = _cross_origin(block, result.events, origins, owners, assignments,
                                    versions, children, lineage)
        if len(result.events) > 1:
            duplicates = _duplicates(block, result.events, origins, assignments)
        retained = ([e for e in result.events if e.event_id not in duplicates]
                    if duplicates else result.events)
        _correct_ownership(block, retained, assignments, lineage, consensuses, versions, children)
    if not children and not duplicates:
        return result
    for unit, c in children:
        units.append(unit)
        coefficients.append(c)
    kept = tuple(assignments.get(e.event_id, e) for e in result.events if e.event_id not in duplicates)
    if not duplicates:
        return replace(result, events=kept)
    trace = []
    for row in result.trace:
        removed = {key: duplicates[key] for key in row['ids'] if key in duplicates}
        if removed:
            row = dict(row, duplicates=removed, before_ownership=row.get('selected', row['ids']),
                       selected=[k for k in row.get('selected', row['ids']) if k not in removed])
        trace.append(row)
    rejected = result.rejected+tuple(e for e in result.events if e.event_id in duplicates)
    return replace(result, events=kept, rejected=rejected, trace=tuple(trace))
