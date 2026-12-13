"""Frozen full-bank proposals on later development voltage; never reads labels or mappings."""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from gensort.inference.refine import _components, refine
from gensort.inference.transfer import _score_proposals, _select_seeds
from gensort.inference.wideband import _ring_bank
from gensort.objective import HISTORY, Noise
from long_mixing import ARMS, inputs
from probe_competition import origin, times


def marginal(noise, groups):
    # The direct sum of the joint model's marginal covariances. No refit,
    # support truncation or arbitrary change to the within-quartet AR filter.
    if not np.array_equal(noise.coordinates, np.eye(len(groups))):
        raise ValueError('marginalization requires physical channel coordinates')
    return Noise(noise.coordinates, noise.phi, noise.covariance * np.equal.outer(groups, groups))


def diagnostics(model, block, center):
    op = model.condition(block.valid)
    screen = op.diagnostics(torch.from_numpy(block.raw-center))
    # diagnostics returns uncentered second moments. Every contact has the
    # same support on this complete block. Include the covariance log det.
    if not block.valid.all():
        raise ValueError('need equal support on every contact')
    energy = float(np.mean(screen['variance']))
    return dict(nll=op.normalization/op.scored+.5*energy, mean_square=energy,
                max_corr=screen['max_correlation_error'], status=screen['status'],
                max_variance_error=float(np.max(abs(np.asarray(screen['variance'])-1))),
                max_band_error=float(np.max(abs(np.asarray(screen['psd_bands'])-1))),
                scored=op.scored)


def pair_test(block, units, coeff, models, seeds):
    """Change only the objective metric; two seeds guarantee all four subsets."""
    radius = len(coeff[0])//2+3
    margin = radius+HISTORY
    population = Counter()
    pool = []
    for group in _components(seeds, radius):
        if len({origin(e.unit_id) for e in group}) == 1:
            population['one_origin'] += 1
        elif len(group) != 2:
            population['larger'] += 1
        elif group[0].sample_index-margin < block.start or group[-1].sample_index+margin >= block.stop:
            population['edge'] += 1
        else:
            token = '|'.join(f'{e.segment_id}:{e.unit_id}:{e.sample_index}' for e in group)
            pool.append((sha256(token.encode()).hexdigest(), group))
    population['eligible'] = len(pool)
    sample = sorted(pool)[:32]
    decisions = []
    for token, group in sample:
        start = group[0].sample_index-margin
        sl = slice(start-block.start, group[-1].sample_index+margin+1-block.start)
        crop = replace(block, start=start, raw=block.raw[sl], valid=block.valid[sl])
        row = dict(token=token, units=[e.unit_id for e in group])
        for name, model in models.items():
            fit = refine(crop, model, units, coeff, group, hypotheses=4, iterations=16,
                         backend='quadratic', sparse=True)
            trace, = fit.trace
            if len(trace['alternatives']) != 4 or trace['truncated']:
                raise ValueError('incomplete pair search')
            row[name] = [e.event_id in trace['selected'] for e in group]
        decisions.append(row)
    return dict(population=population, pairs=decisions)


def forecast(block, train, units, coeff, models, geometry, center):
    result = {}
    for name, model in models.items():
        raw = _score_proposals(block, units, coeff, 7., 'reference', model, train)
        peaks = defaultdict(list)
        for score, t, u, kernel, amp in raw:
            peaks[u.unit_id].append(block.start+t)
        # Suppression uses the same joint kernel dot products in both arms.
        # Only the scores, candidate locations, gains and ordering may change.
        fixed = [(s, t, u, geometry[u.key], a) for s, t, u, _, a in raw]
        seeds = _select_seeds(block, fixed)
        native = times(_select_seeds(block, raw))
        if name == 'joint' and times(seeds) != native:
            raise ValueError('training geometry changed on held voltage')
        result[name] = dict(voltage=diagnostics(model, block, center), peaks=peaks,
                            selected=times(seeds), native=native,
                            refinement=pair_test(block, units, coeff, models, seeds))
    return result


def replay(train, held, trace, arm, center):
    _, noise, support, units, coeff = _ring_bank(train, 'local' if arm == 'innovation' else 'overlap')
    models = dict(joint=noise, marginal=marginal(noise, train.group_ids))
    proposals = _score_proposals(train, units, coeff, 7., 'reference', noise, None)
    geometry = {u.key: kernel for _, _, u, kernel, _ in proposals}
    selected = _select_seeds(train, proposals)
    if set(geometry) != {u.key for u in units} or times(selected) != trace[arm]['stages']['matched']:
        raise ValueError('incomplete bank or mismatch with archived training proposals')
    bank = sha256()
    for u, c in zip(units, coeff, strict=True):
        bank.update(json.dumps([u.key, u.baseline_amplitude_uv]).encode())
        bank.update(c.tobytes())
    return dict(units=[u.unit_id for u in units], training_seeds=len(selected), background_rows=support,
                bank_sha256=bank.hexdigest(), phi_sha256=sha256(noise.phi).hexdigest(),
                covariance_sha256={k: sha256(v.covariance).hexdigest() for k, v in models.items()},
                held=[forecast(b, train, units, coeff, models, geometry, center) for b in held])


def main(key, digest):
    blocks, trace = inputs(key, digest)
    train, *held = blocks
    # Restore the original first-window segment ID used in the sealed bank.
    train = replace(train, clock=replace(train.clock, segment_id=key))
    center = np.median(train.raw, axis=0)
    windows = [sha256(b.raw).hexdigest() for b in blocks]
    result = {arm: replay(train, held, trace, arm, center) for arm in ARMS}
    if windows != [sha256(b.raw).hexdigest() for b in blocks]:
        raise ValueError('input voltage changed')
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1'} & sys.modules.keys():
        raise RuntimeError('unexpected scoring dependency')
    return dict(key=key, windows=windows, arms=result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(main(*sys.argv[1:]), sort_keys=True, allow_nan=False))
