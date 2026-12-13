"""Development replay of the first 30 s. No reference times or mappings."""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from gensort.contracts import Block, Clock
from gensort.inference.explicit import background
from gensort.inference.refine import _components, refine
from gensort.inference.transfer import _score_proposals, _select_seeds, matched_seeds
from gensort.inference.wideband import _ring_bank, spike_band
from gensort.objective import HISTORY, Noise, fit_noise
from long_mixing import ARMS, FRAMES, RATE, banks, predict
from train_mixing import witness


def inputs(key):
    seal = json.loads(Path('verification/paired_range_seals.json').read_text())['predictions'][key]
    data = Path(f'runs/{key}-range-1.json').read_bytes()
    if sha256(data).hexdigest() != seal['sha256'][0]:
        raise ValueError('wrong prediction archive')
    original = json.loads(data)
    raw = np.load(f'runs/{key}-acquisition.npy', mmap_mode='r', allow_pickle=False)
    if raw.shape != (FRAMES, 32) or raw.dtype != np.int16 or sha256(raw).hexdigest() != original['source']:
        raise ValueError('wrong voltage')
    b = spike_band(Block(Clock(key, 'adc', FRAMES, 0., 2*RATE), 0, tuple(map(str, range(32))),
                         tuple(str(j//4) for j in range(32)), raw, np.ones_like(raw, bool), (1e6,)*32, (0.,)*32))
    if original['key'] != key or sha256(b.raw).hexdigest() != seal['voltage']:
        raise ValueError('analysis grid changed')
    return b, original['trace']


def origin(uid):
    return int(uid.split(':')[1])


def times(events):
    out = defaultdict(list)
    for e in events:
        out[e.unit_id].append(e.sample_index)
    return dict(out)


def local_stages(block, trace, arm, units, coeff, noise):
    result = {k: {} for k in ('transport', 'original', 'complete', 'marginal')}
    for g in range(8):
        local = witness(block, g)
        trains = {u: t for u, t in trace[arm]['stages']['final'].items() if origin(u) == g}
        _, waves = banks(local, trains)
        if not waves:
            continue
        triggers = trace['innovation']['stages']['trigger'][str(g)]
        clean = background(local, ({'sample_index': t} for t in triggers))
        calibration, _ = fit_noise(local.raw, local.valid, clean)
        result['transport'].update(times(predict([local], waves, calibration, 0)[0]))
        ix = slice(4*g, 4*g+4)
        # Project the original fixed-gain kernel, without re-normalizing it.
        group = [replace(u, support_channel_ids=local.channel_ids, group_ids=(str(g),))
                 for u in units if origin(u.unit_id) == g]
        kernels = [c[:, ix] for u, c in zip(units, coeff, strict=True) if origin(u.unit_id) == g]
        subset = [i for i, u in enumerate(group) if u.unit_id in waves]
        def project(us, cs, model):
            return times(matched_seeds(local, us, cs, noise=model))
        complete = project(group, kernels, calibration)
        eligible = complete if len(subset) == len(group) else project(
            [group[i] for i in subset], [kernels[i] for i in subset], calibration)
        marginal = Noise(np.eye(4), noise.phi[ix], noise.covariance[ix, ix])
        result['original'].update(eligible)
        result['complete'].update(complete)
        result['marginal'].update(project(group, kernels, marginal))
    return result


def within(block, proposals):
    # Same scores and kernels; allow suppression only within the origin quartet.
    groups = defaultdict(list)
    for row in proposals:
        groups[origin(row[2].unit_id)].append(row)
    return times(e for group in groups.values() for e in _select_seeds(block, group))


def decisions(stages):
    # One peak per unit per three samples; refinement moves <=1 sample.
    # Therefore the surviving centers have a unique order-preserving lineage.
    kept = {}
    for uid, ts in stages['matched'].items():
        rejected = set(stages['rejected'].get(uid, ()))
        if not rejected.issubset(ts) or any(b-a < 3 for a, b in zip(ts, ts[1:])):
            raise ValueError('ambiguous proposal lineage')
        retained = [t for t in ts if t not in rejected]
        for seed, final in zip(retained, stages['final'].get(uid, ()), strict=True):
            if abs(seed-final) > 1:
                raise ValueError('refinement exceeded radius')
            kept[uid, seed] = final
    return kept


def intervention(block, model, units, coeff, seeds, kept):
    radius = len(coeff[0])//2+3
    margin = radius+HISTORY
    population = Counter()
    pool = []
    for group in _components(seeds, radius):
        if len({origin(e.unit_id) for e in group}) == 1:
            continue
        population['mixed'] += 1
        if len(group) > 8:
            population['large'] += 1
        elif group[0].sample_index-margin < block.start or group[-1].sample_index+margin >= block.stop:
            population['edge'] += 1
        else:
            token = sha256('|'.join(e.event_id for e in group).encode()).hexdigest()
            pool.append((token, group))
    changes = defaultdict(Counter)
    sample = sorted(pool)[:96]
    for _, group in sample:
        start = group[0].sample_index-margin
        sl = slice(start-block.start, group[-1].sample_index+margin+1-block.start)
        crop = replace(block, start=start, raw=block.raw[sl], valid=block.valid[sl])
        def solve(events):
            fit = refine(crop, model, units, coeff, events, hypotheses=4, iterations=16,
                         backend='quadratic', sparse=True)
            return {e.event_id: e.sample_index+e.fractional_offset for e in fit.events}
        joint = solve(group)
        parts = defaultdict(list)
        for e in group:
            expected = kept.get((e.unit_id, e.sample_index))
            if joint.get(e.event_id) != expected:
                raise ValueError('joint decision or fractional position differs from archive')
            parts[origin(e.unit_id)].append(e)
        for part in parts.values():
            alone = solve(part)
            for e in part:
                pair = ('keep' if e.event_id in joint else 'drop', 'keep' if e.event_id in alone else 'drop')
                changes[e.unit_id]['_'.join(pair)] += 1
    return dict(population=population, eligible=len(pool), sampled=len(sample),
                sample_sha256=sha256(''.join(t for t, _ in sample).encode()).hexdigest(), transitions=changes)


def replay(block, trace, arm):
    stages = trace[arm]['stages']
    _, noise, support, units, coeff = _ring_bank(block, 'local' if arm == 'innovation' else 'overlap')
    if not np.array_equal(noise.coordinates, np.eye(32)):
        raise ValueError('expected physical-channel AR coordinates')
    series = local_stages(block, trace, arm, units, coeff, noise)
    proposals = _score_proposals(block, units, coeff, 7., 'reference', noise, None)
    selected = _select_seeds(block, proposals)
    if times(selected) != stages['matched']:
        raise ValueError('full-probe replay differs from sealed matched proposals')
    series['within'] = within(block, proposals)
    if arm == 'overlap':
        core = []
        for u, c in zip(units, coeff, strict=True):
            i = 4*origin(u.unit_id)
            zero = np.zeros_like(c)
            zero[:, i:i+4] = c[:, i:i+4]
            core.append(zero)
        series['joint_core'] = within(block, _score_proposals(block, units, core, 7., 'reference', noise, None))
    else:
        series['joint_core'] = series['within']
    paired = intervention(block, noise, units, coeff, selected, decisions(stages))
    return dict(background_rows=support, matched=len(selected), series=series, intervention=paired)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    key, = sys.argv[1:]
    block, trace = inputs(key)
    result = {arm: replay(block, trace, arm) for arm in ARMS}
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1'} & sys.modules.keys():
        raise RuntimeError('unexpected scoring dependency')
    print(json.dumps(result, allow_nan=False, sort_keys=True))
