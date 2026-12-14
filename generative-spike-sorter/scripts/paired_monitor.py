"""Synthetic acquisition study: a simultaneous pickup monitor per active site."""
from dataclasses import replace
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from gensort.contracts import Block, Clock
from gensort.objective import Noise
from held_whitening import marginal
from proposal_union import RATE, bank
from shared_transient import fit, proposals


SITES = ('0', '4')
GROUPS = ('a', 'b')


def contrast(name, samples):
    # Each row has two active channels then their two simultaneous monitors.
    if samples.ndim != 2 or samples.shape[1] != 4 or samples.dtype != np.float64:
        raise ValueError('need two matched pairs of physical voltages')
    y = samples[:, :2] - samples[:, 2:]
    return Block(Clock(name, 'adc', len(y), 0., RATE), 0, SITES, GROUPS, y,
                 np.ones_like(y, dtype=bool), (1., 1.), (0., 0.))


def replay(path):
    units, coeff = bank()
    units = [replace(u, support_channel_ids=SITES) for u in units]
    coeff = [c[:, ::4] for c in coeff]
    results = []
    with np.load(path, allow_pickle=False) as data:
        keys = ('calibration', 'active_covariance', 'voltage')
        if set(data.files) != set(keys):
            raise ValueError('only calibration, active covariance and paired voltage allowed')
        for train, cov, windows in zip(*(data[k] for k in keys), strict=True):
            # Profiling an arbitrary common sample on each matched pair gives
            # this difference and covariance, including under the no-spike null.
            noise = Noise(np.eye(2), np.zeros((2, 4)), cov + np.eye(2))
            local = marginal(noise, GROUPS)
            cal = contrast('training', train)
            forecasts = []
            for x in windows:
                held = contrast('held', x)
                seeds, union, budget = proposals(cal, held, units, coeff, noise, local)
                joint = fit(held, units, coeff, noise, seeds)
                full = joint if seeds == union else fit(held, units, coeff, noise, union)
                forecasts.append(dict(voltage=sha256(x).hexdigest(), budget=budget,
                                      monitor_joint=joint, monitor_union=full))
            results.append(forecasts)
    if {'gensort.synthetic', 'gensort.evaluation', 'gensort.reference_scores', 'gensort.legacy_v1',
        'independent_eval', 'candidate_trace'} & sys.modules.keys() or any(
            name.endswith('_controls') for name in sys.modules):
        raise RuntimeError('evaluation code loaded in fitting process')
    return results


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]), sort_keys=True, allow_nan=False))
