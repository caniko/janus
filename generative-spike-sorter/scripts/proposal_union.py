"""Experimental fixed-bank replay. Only calibration, covariance and voltage enter here."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import chain
import json
import sys

import numpy as np
import torch

from gensort.contracts import Block, Clock, Unit
from gensort.inference.refine import _components, refine
from gensort.inference.transfer import _score_proposals, _select_seeds
from gensort.model import fit_coefficients
from gensort.objective import Noise
from held_whitening import marginal


RATE = 15000.
CONTACTS = tuple(map(str, range(8)))
GROUPS = ('a',)*4 + ('b',)*4


def bounded_union(joint, local, scores, radius):
    """Preserve every joint seed. Bound additions even when local peaks join chains."""
    occupied = {(e.key, e.sample_index) for e in joint}
    extras = []
    for e in local:
        # Same atom with overlapping +/-1 sample refinement intervals.
        if not any((e.key, e.sample_index+d) in occupied for d in range(-2, 3)):
            extras.append(replace(e, event_id='marginal:'+e.event_id))
    counts = Counter(duplicates=len(local)-len(extras), added=0, capped=0)
    if not extras:
        return joint, counts
    out = list(joint)
    for group in _components(chain(joint, extras), radius):
        options = [e for e in group if (e.key, e.sample_index) not in occupied]
        # At most one extra pair, never push a component above the quadratic
        # backend's eight-seed limit. Dense original components stay intact.
        room = min(2, max(0, 8-(len(group)-len(options))))
        options.sort(key=lambda e: (-scores[e.key, e.sample_index], e.sample_index, e.key))
        chosen = options[:room]
        out.extend(chosen)
        counts['added'] += len(chosen)
        counts['capped'] += len(options)-len(chosen)
    out.sort(key=lambda e: (e.sample_index, e.key))
    return out, counts


def bank():
    lag = np.arange(-15, 16, dtype=float)
    pulse = -np.exp(-.5*(lag/1.3)**2)+.32*np.exp(-.5*((lag-4)/2.3)**2)
    units, coeff = [], []
    for i in (0, 4):
        units.append(Unit(unit_id=str(i), template_version='held', baseline_amplitude_uv=20.,
                          reference_grid_id='physical', baseline_status='declared_reference',
                          calibration_record_id='fixed', support_channel_ids=CONTACTS, group_ids=('a', 'b')))
        wave = np.zeros((31, 8))
        wave[:, i] = pulse/np.linalg.norm(pulse)
        coeff.append(fit_coefficients(wave))
    return units, coeff


def block(name, x):
    return Block(Clock(name, 'adc', len(x), 0., RATE), 0, CONTACTS, GROUPS, x,
                 np.ones(x.shape, bool), (1.,)*8, (0.,)*8)


def report(events):
    return [[e.unit_id, e.sample_index, e.fractional_offset, e.amplitude_rel] for e in events]


def predict(train, held, noise, units, coeff):
    def proposals(metric):
        return _score_proposals(held, units, coeff, 7., 'reference', metric, train)
    joint = _select_seeds(held, proposals(noise))
    raw = proposals(marginal(noise, held.group_ids))
    local = _select_seeds(held, raw)
    scores = {(u.key, held.start+t): s for s, t, u, _, _ in raw}
    union, counts = bounded_union(joint, local, scores, len(coeff[0])//2+3)
    result = {}
    for name, seeds in [('joint', joint), ('marginal', local), ('union', union)]:
        if name != 'joint' and seeds == joint:
            result[name] = result['joint']
            continue
        fit = refine(held, noise, units, coeff, seeds, hypotheses=4, iterations=16,
                     backend='quadratic', sparse=True)
        if any('after' not in t or t['after'] > t['before'] for t in fit.trace):
            raise ValueError('incomplete or worsening component')
        result[name] = dict(seeds=report(seeds), final=report(fit.events),
                            rejected=len(fit.rejected), truncated=sum(t['truncated'] for t in fit.trace),
                            largest=max((len(t['ids']) for t in fit.trace), default=0),
                            gain_vs_null=sum(t['alternatives'][0]['score']-t['after'] for t in fit.trace),
                            search=Counter(a['status'] for t in fit.trace for a in t['alternatives']))
    return dict(voltage=sha256(held.raw).hexdigest(), budget=counts, arms=result)


def replay(path):
    units, coeff = bank()
    results = []
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {'calibration', 'covariance', 'voltage'}:
            raise ValueError('voltage-only archive required')
        for i, (x, cov, windows) in enumerate(zip(arrays['calibration'], arrays['covariance'],
                                                   arrays['voltage'], strict=True)):
            train = block('calibration', x)
            noise = Noise(np.eye(8), np.zeros((8, 4)), cov)
            results.append([predict(train, block(f'{i}:{j}', y), noise, units, coeff)
                            for j, y in enumerate(windows)])
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'union_controls'} & sys.modules.keys():
        raise RuntimeError('evaluation code loaded in fitting process')
    return results


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
