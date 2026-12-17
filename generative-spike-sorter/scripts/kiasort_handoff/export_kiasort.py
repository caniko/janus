"""Export one completed KIASORT run from MATLAB's configured Python."""
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np


def _vector(folder, name):
    path = folder / f'{name}.h5'
    with h5py.File(path, 'r') as source:
        data = source.get(name)
        if (not isinstance(data, h5py.Dataset) or data.shape is None
                or not (data.ndim == 1 or (data.ndim == 2 and 1 in data.shape))
                or data.dtype.kind not in 'iuf'):
            raise ValueError(f'{path}: expected numeric vector /{name}')
        values = data[...].reshape(-1)
    # Compare in Python so narrow dataset types never have to represent the bounds.
    if values.size and not (-2**53 < values.min().item() and values.max().item() < 2**53):
        raise ValueError(f'{path}: expected finite values within MATLAB integer precision')
    if values.dtype.kind == 'f' and (values != np.trunc(values)).any():
        raise ValueError(f'{path}: expected exact integers')
    return values.astype('<i8', copy=False)


def export_row(out, metadata):
    row = json.loads(metadata)
    folder = Path(out) / 'RES_Sorted'
    if not all((folder / f'{name}.h5').is_file() for name in ('spike_idx', 'unifiedLabels')):
        raise ValueError(f'{folder}: missing final HDF5 pair; cannot infer zero units')
    idx = _vector(folder, 'spike_idx')
    labels = _vector(folder, 'unifiedLabels')
    # kiaSort_main_sortData stores one-based local index + start_sample - 1.
    if idx.size != labels.size or (idx < 1).any() or (idx > 30 * row['sample_rate_hz']).any():
        raise ValueError(f'{folder}: inconsistent lengths or invalid one-based samples')
    trains = {}
    for unit in np.unique(labels[labels >= 0]):
        samples = idx[labels == unit]
        samples.sort()
        samples -= 1
        if (samples[1:] == samples[:-1]).any():
            raise ValueError(f'{folder}: duplicate sample in unit {unit}')
        trains[f'u{unit}'] = samples.tolist()
    if not trains:
        # Hash the validated vectors, not HDF5 container metadata that can vary by run.
        row['zero_units'] = dict(rows=idx.size, spike_idx_sha256=sha256(idx).hexdigest(),
                                 unifiedLabels_sha256=sha256(labels).hexdigest())
    row['trains'] = trains
    return json.dumps(row, allow_nan=False, separators=(',', ':'))
