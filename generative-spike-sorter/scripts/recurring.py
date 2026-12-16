"""Experimental ownership split, independent of recording and scoring adapters."""
import numpy as np
from scipy.cluster.hierarchy import linkage, to_tree

from gensort.inference import footprint as fp


def recurring(block, times, ids, audit):
    """Return original row indices for a recurrent minority; times are block-local."""
    rate = block.clock.rate_hz
    radius = max(1, round(.00027*rate))
    t = times[ids]
    # Fold membership and isolation follow the clock, not the event table order.
    if np.any(t[1:] < t[:-1]):
        order = np.argsort(t, kind='stable')
        ids = [ids[j] for j in order]
        t = t[order]
    valid = fp._supported(block, np.floor(t).astype(int), radius, radius+1)
    # Neither member of a close pair can teach or join the alternative.
    close = np.diff(t) <= .010*rate
    ix = np.flatnonzero(valid & ~(np.r_[False, close] | np.r_[close, False]))
    audit['isolated'] = len(ix)
    if not 16 <= len(ix) <= 1024:
        audit['stop'] = 'support'
        return []

    # Isolation puts the boundary farther apart than two interpolation halos.
    waves = fp._windows(block, t[ix], radius)
    x = waves.reshape(len(ix), -1)
    norms = np.linalg.norm(x, axis=1)
    if not norms.all():
        audit['stop'] = 'flat'
        return []
    x = x / norms[:, None]
    energy = norms**2
    folds = np.array_split(np.arange(len(ix)), 2)
    groups = []
    for fold in folds:
        tree = to_tree(linkage(x[fold], method='ward'))
        groups.append(sorted((fold[c.pre_order()] for c in (tree.left, tree.right)),
                             key=len, reverse=True))
    support = [[len(part) for part in pair] for pair in groups]
    audit['support'] = support
    means = np.array([[x[part].mean(axis=0) for part in pair] for pair in groups])
    strength = np.linalg.norm(means, axis=2)
    if not strength.all():
        audit['stop'] = 'flat'
        return []
    means /= strength[:, :, None]
    # Require the *same* minority in each half, not gain drift or a swap.
    similarity = means[0] @ means[1].T
    audit['replication'] = similarity.diagonal().tolist()
    if any(b < 4 or a == b for a, b in support):
        audit['stop'] = 'minority_support'
        return []
    if (similarity.diagonal().min() < .9 or max(similarity[0, 1], similarity[1, 0]) >= .9
            or np.any(np.sum(means[:, 0]*means[:, 1], axis=1) > .85)):
        audit['stop'] = 'shape'
        return []

    selected = []
    audit['held'] = []
    for side, (main, other) in enumerate(groups):
        train = folds[1-side]
        bank = means[1-side]
        pooled = x[train].mean(axis=0)
        length = np.linalg.norm(pooled)
        if not length:
            audit['stop'] = 'flat'
            return []
        pooled /= length
        # Positive least-squares voltage savings on opposite-half windows.
        # Check each independently discovered class, not just its best calls.
        gain = np.maximum(0, x @ bank.T)**2
        single = np.maximum(0, x @ pooled)**2
        advantage = gain[:, 1] - gain[:, 0]
        for label, part in enumerate((main, other)):
            better = advantage[part] > 0 if label else advantage[part] < 0
            saved = energy[part] @ (gain[part, label] - single[part])
            if np.mean(better) < .7 or saved <= 0:
                audit['stop'] = 'held_gain'
                return []

        # A second shape can ride on a valid local spike. Protect the main
        # pulse on its own strongest contacts, including when attenuated.
        pulse = bank[0].reshape(waves.shape[1:])
        power = np.linalg.norm(pulse, axis=0)
        mask = power >= .75*power.max()
        local = pulse[:, mask].ravel()
        local /= np.linalg.norm(local)
        y = waves[:, :, mask].reshape(len(ix), -1)
        projection = y @ local
        typical = np.median(projection[groups[1-side][0]])
        if typical <= 0:
            audit['stop'] = 'local_scale'
            return []
        # A silent main contact has no pulse to protect. Its cosine is undefined.
        local_norm = np.linalg.norm(y[other], axis=1)
        aligned = (local_norm > 0) & (projection[other] >= .8*local_norm)
        weak = (projection[other] < typical/np.sqrt(2)) & ~aligned
        keep = (gain[other, 1] >= .36) & (advantage[other] >= .1) & (gain[other, 1] > single[other])
        winners = other[keep & weak]
        audit['held'].append(len(winners))
        selected.extend(ids[j] for j in ix[winners])
    if min(audit['held']) < 4:
        audit['stop'] = 'protected_support'
        return []
    audit['stop'] = 'split'
    return selected
