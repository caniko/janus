"""Voltage-only shared-reference replay. No injection schedule or assignment step."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from gensort.contracts import Block, Clock, Unit
from gensort.inference.transfer import matched_seeds
from gensort.model import fit_coefficients
from reference_audit import CHANNELS, GROUPS, LAG, RATE, SHIFT, aligned, coefficient


SITES = CHANNELS[1:]
FS = RATE / 2


def scale(y):
    z = y[SHIFT+LAG:-LAG, 1:]
    return np.median(abs(z-np.median(z, axis=0)), axis=0)/.67448975


def bank(calibration):
    # One fixed local proposal per contact, same physical bank in every arm.
    t = np.arange(-20, 21)*1000/FS
    wave = -np.exp(-.5*(t/.087)**2) + .32*np.exp(-.5*((t-.267)/.153)**2)
    wave /= np.linalg.norm(wave)
    units, coeff = [], []
    for i, sigma in enumerate(scale(calibration)):
        units.append(Unit(unit_id=SITES[i], template_version='reference-stress-1',
                          baseline_amplitude_uv=20*sigma, reference_grid_id='physical',
                          baseline_status='declared_reference', calibration_record_id='first',
                          support_channel_ids=SITES, group_ids=GROUPS[1:]))
        nodes = np.zeros((len(wave), len(SITES)))
        nodes[:, i] = wave
        coeff.append(fit_coefficients(nodes))
    return units, coeff


def contrast(y, model):
    v = y[SHIFT+LAG:-LAG, 1:]
    if model is not None:
        v = v.copy()
        for i, (gain, delay) in enumerate(zip(*model, strict=True)):
            v[:, i] -= gain*aligned(y, delay)
    return Block(Clock('window', 'analysis', len(y), 0., FS), SHIFT+LAG,
                 SITES, GROUPS[1:], v, np.ones_like(v, bool), (1.,)*3, (0.,)*3)


def forecast(calibration, voltage):
    units, coeff = bank(calibration)
    models = {'raw': None, 'unit': (np.ones(3), np.zeros(3, dtype=int)),
              'fit': coefficient(calibration, 0), 'shifted': coefficient(calibration, SHIFT)}
    train = {k: contrast(calibration, m) for k, m in models.items()}
    windows = []
    for x in voltage:
        row = {'sha256': sha256(x).hexdigest()}
        for arm, model in models.items():
            block = contrast(x, model)
            peaks = matched_seeds(block, units, coeff, calibration=train[arm])
            row[arm] = {key: [] for key in SITES}
            for e in peaks:
                row[arm][e.unit_id].append(e.sample_index)
        windows.append(row)
    params = {k: dict(gain=m[0].tolist(), delay=m[1].tolist())
              for k, m in models.items() if m is not None}
    return dict(calibration=sha256(calibration).hexdigest(), windows=windows, models=params)


def replay(path):
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ['calibration', 'voltage']:
            raise ValueError('only calibration and anonymous voltage allowed')
        calibration, voltage = data['calibration'], data['voltage']
        if (calibration.ndim != 2 or calibration.shape[1] != 4 or voltage.ndim != 3
                or voltage.shape[1:] != calibration.shape or not len(voltage)
                or any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (calibration, voltage))):
            raise ValueError('invalid voltage block')
        return forecast(calibration, voltage)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = sorted(Path(sys.argv[1]).glob('*.npz'))
    if not paths:
        raise SystemExit('no staged voltage')
    for path in paths:
        row = replay(path)
        if {'gensort.synthetic', 'gensort.evaluation', 'gensort.legacy_v1',
            'reference_injections', 'real_qualification'} & sys.modules.keys():
            raise RuntimeError('evaluation code loaded in fitting process')
        print(json.dumps(row, sort_keys=True, allow_nan=False))
