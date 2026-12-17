"""Export one completed KIASORT run from MATLAB's configured Python."""
from hashlib import sha256
import json
from pathlib import Path


def writer_rows(row):
    """Counts returned by the one upstream writer call, attested after normal return."""
    writer = row.get('writer')
    if (not isinstance(writer, dict) or writer.keys() != {'completed', 'spike_idx', 'unifiedLabels'}
            or writer['completed'] is not True or type(writer['spike_idx']) is not int
            or type(writer['unifiedLabels']) is not int
            or not 0 <= writer['spike_idx'] == writer['unifiedLabels']):
        raise ValueError('missing or inconsistent completed writer counts')
    return writer['spike_idx']


def _vector(folder, name):
    import h5py
    import numpy as np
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
    import numpy as np

    row = json.loads(metadata)
    folder = Path(out) / 'RES_Sorted'
    count = writer_rows(row)
    if 'zero_units' in row or 'trains' in row:
        raise ValueError('unexpected predictions in MATLAB metadata')
    if count == 0 and folder.is_dir() and not any(folder.iterdir()):
        row.update(trains={}, zero_units=dict(kind='writer_empty', rows=0))
        return json.dumps(row, allow_nan=False, separators=(',', ':'))
    if not all((folder / f'{name}.h5').is_file() for name in ('spike_idx', 'unifiedLabels')):
        raise ValueError(f'{folder}: missing final HDF5 pair; cannot infer zero units')
    idx = _vector(folder, 'spike_idx')
    labels = _vector(folder, 'unifiedLabels')
    # kiaSort_main_sortData stores one-based local index + start_sample - 1.
    if not idx.size == labels.size == count or (idx < 1).any() or (idx > 30 * row['sample_rate_hz']).any():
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
        row['zero_units'] = dict(kind='hdf5', rows=idx.size, spike_idx_sha256=sha256(idx).hexdigest(),
                                 unifiedLabels_sha256=sha256(labels).hexdigest())
    row['trains'] = trains
    return json.dumps(row, allow_nan=False, separators=(',', ':'))


def compare_replays(first, second):
    """Contributor preflight only. Local ingest independently validates every receipt."""
    keys = [a['key'] for a in json.loads(Path(__file__).with_name('opened_16_manifest.json').read_bytes())]
    previous = previous_id = None
    for path in (first, second):
        data = path.read_bytes()
        rows = json.loads(data)
        if [r['key'] for r in rows] != keys or len({r['replay_id'] for r in rows}) != 1:
            raise ValueError(f'{path}: wrong panel or mixed runs')
        run = rows[0]['replay_id']
        for row in rows:
            writer_rows(row)
            del row['replay_id'], row['wall_seconds']
        if previous is not None and (run == previous_id or rows != previous):
            raise ValueError('need two fresh runs with matching predictions and evidence')
        trains = json.dumps({r['key']: r['trains'] for r in rows}, sort_keys=True).encode()
        print(path, 'archive', sha256(data).hexdigest(), 'trains', sha256(trains).hexdigest())
        previous, previous_id = rows, run


if __name__ == '__main__':
    compare_replays(Path('replay1/handoff.json'), Path('replay2/handoff.json'))
