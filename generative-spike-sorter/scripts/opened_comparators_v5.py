"""Live comparators on the fixed ADR-29 panel. Only cached opened data, never v5 cases."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

import autopsy_v4 as opened
import paired_v4
import paired_v5 as blind


PANEL = Path('verification/pre_seal_v5_dev.json')


def predict(v3, v4, headers, root, key):
    if key not in opened.PANEL:
        raise ValueError('not an opened recording')
    p = blind.protocol()
    block, raw = opened.voltage(key, v3, v4)
    with headers.open() as ledger:
        record, = (r for r in map(json.loads, ledger) if r['role'] == key)
    values = record['header']['values']
    xyz = np.column_stack([values[f'/general/extracellular_ephys/electrodes/{c}'] for c in 'xyz'])
    if xyz.shape != (32, 3) or raw.dtype != np.int16:
        raise ValueError('wrong probe or acquisition')
    voltage = blind.digest(block.raw)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'opened.npz'
        np.savez(path, raw=raw, xyz=xyz)
        ks = blind.kilosort(path, p['options']['kilosort4'])
    trains = dict(kilosort4=ks, lupin=paired_v4.lupin(block), mountainsort5=paired_v4.comparator(block))
    if voltage != blind.digest(block.raw) or blind.EVALUATORS.intersection(sys.modules):
        raise ValueError('mutated input or imported evaluator')
    with (root/f'{key}.json').open('x') as out:
        json.dump(dict(asset_id=record['asset']['identifier'], voltage_sha256=voltage,
                       xyz_sha256=blind.digest(xyz), trains=trains), out, sort_keys=True, allow_nan=False)


def report(v3, v4, headers, root, refs):
    p = blind.protocol()
    base = json.loads(blind.committed(PANEL))
    predictions = {key: opened.load(root/f'{key}.json') for key in opened.PANEL}
    cells = {}
    for key, row in predictions.items():
        original = base['cells'][key]
        opened.check(row['voltage_sha256'], original['voltage_sha256'], key)
        times = opened.reference(key, v3, v4, refs)
        scores = {a: blind.metrics(times, series) for a, series in row.pop('trains').items()}
        for arm in ('lupin', 'mountainsort5'):
            opened.check(scores[arm]['sha256'], original['scores'][arm]['sha256'], (key, arm))
        scores['production'] = {k:original['scores']['production'][k] for k in ('tp','reference','mapped_events','sha256')}
        r = scores['production']
        r['f1'] = str(Fraction(2*r['tp'], r['reference']+r['mapped_events']))
        cells[key] = dict(row, scores=scores)
    return dict(scope='Opened only. Live comparators, verified two-replay Production from pre_seal_v5_dev. '
                      'Kilosort4 is supplemental; keep the original ADR-29 identifiable membership.',
                protocol_sha256=blind.digest(blind.PROTOCOL.read_bytes()), versions=p['versions'],
                ledger_sha256=blind.digest(headers.read_bytes()), cells=cells,
                pooled={k:blind.aggregate([cells[key] for key in base['pooled'][k]['cells']])
                        for k in ('all', 'identifiable')})


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action, v3, v4, headers, root, arg = sys.argv[1:]
    paths = map(Path, (v3, v4, headers, root))
    if action == 'report':
        print(json.dumps(report(*paths, Path(arg)), indent=2, allow_nan=False))
    elif action == 'predict':
        predict(*paths, arg)
    else:
        raise ValueError(action)
