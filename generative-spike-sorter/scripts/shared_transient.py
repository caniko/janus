"""Fixed-bank diagnostic: compete spikes with a common voltage on all contacts."""
from collections import Counter
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from gensort.inference.refine import refine
from gensort.inference.transfer import _score_proposals, _select_seeds, matched_seeds
from gensort.objective import Noise
from held_whitening import marginal
from proposal_union import bank, block, bounded_union, report


def profile_shared(noise):
    """Eliminate one equal-loading nuisance per frame, including in the null.

    For residual r and physical covariance C, min_a ||r - a 1||²_{C^-1}
    equals ||D r||²_{(D C Dᵀ)^-1} for any full contrast basis D. Apply D
    to templates AND voltage; a common shift cannot change their competition.
    Only complete zero-AR fixtures. No assertion about real contact gains.
    """
    n = len(noise.covariance)
    if n < 2 or noise.phi.any() or not np.array_equal(noise.coordinates, np.eye(n)):
        raise ValueError('need physical coordinates and temporally independent noise')
    contrast = np.eye(n)[:-1]
    contrast[:, -1] = -1.
    return Noise(contrast, noise.phi[:-1], contrast @ noise.covariance @ contrast.T)


def proposals(train, held, units, coeff, joint, local):
    seeds = matched_seeds(held, units, coeff, noise=joint, calibration=train)
    raw = _score_proposals(held, units, coeff, 7., 'reference', local, train)
    scores = {(u.key, held.start+t): score for score, t, u, _, _ in raw}
    union, budget = bounded_union(seeds, _select_seeds(held, raw), scores, len(coeff[0])//2+3)
    return seeds, union, budget


def fit(held, units, coeff, noise, seeds):
    result = refine(held, noise, units, coeff, seeds, hypotheses=4, iterations=16,
                    backend='quadratic', sparse=True)
    if any('after' not in t or t['after'] > t['before'] for t in result.trace):
        raise ValueError('incomplete or worsening component')
    return dict(seeds=report(seeds), final=report(result.events), rejected=len(result.rejected),
                components=len(result.trace), nulls=sum(not t['selected'] for t in result.trace),
                truncated=sum(t['truncated'] for t in result.trace),
                gain_vs_null=sum(t['alternatives'][0]['score']-t['after'] for t in result.trace),
                search=Counter(a['status'] for t in result.trace for a in t['alternatives']))


def predict(train, held, units, coeff, noise, local, shared, shared_local):
    joint, union, budget = proposals(train, held, units, coeff, noise, local)
    _, redetected, other = proposals(train, held, units, coeff, shared, shared_local)
    baseline = fit(held, units, coeff, noise, joint)
    raw = baseline if joint == union else fit(held, units, coeff, noise, union)
    fixed = fit(held, units, coeff, shared, union)
    full = fixed if union == redetected else fit(held, units, coeff, shared, redetected)
    return dict(voltage=sha256(held.raw).hexdigest(), budget=budget, redetected_budget=other,
                arms=dict(joint=baseline, union=raw, fixed=fixed, redetected=full))


def replay(path):
    units, coeff = bank()
    results = []
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'calibration', 'covariance', 'voltage'}:
            raise ValueError('voltage-only archive required')
        for i, (x, cov, windows) in enumerate(zip(data['calibration'], data['covariance'],
                                                   data['voltage'], strict=True)):
            train = block('calibration', x)
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            local = marginal(noise, train.group_ids)
            models = noise, local, profile_shared(noise), profile_shared(local)
            results.append([predict(train, block(f'{i}:{j}', y), units, coeff, *models)
                            for j, y in enumerate(windows)])
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'union_controls', 'transient_controls', 'independent_eval'} & sys.modules.keys():
        raise RuntimeError('evaluation code loaded in fitting process')
    return results


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
