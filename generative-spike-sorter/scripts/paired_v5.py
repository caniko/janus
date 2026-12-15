"""ADR-31. Run from generative-spike-sorter: stage, predict, seal, commit, score."""
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


PROTOCOL = Path('verification/sealed_paired_v5_protocol.json')
SEALS = Path('verification/sealed_paired_v5_seals.json')
ARMS = ('production', 'lupin', 'mountainsort5', 'kilosort4')
EVALUATORS = {'gensort.evaluation', 'gensort.synthetic', 'gensort.reference_scores'}


def digest(data):
    return sha256(data).hexdigest()


def committed(path):
    data = subprocess.check_output(['git', 'show', f'HEAD:./{path}'])
    if path.read_bytes() != data:
        raise ValueError(f'uncommitted {path}')
    return data


def protocol():
    p = json.loads(committed(PROTOCOL))
    if digest(committed(Path('scripts/paired_v5.py'))) != p['runner_sha256']:
        raise ValueError('runner differs from protocol')
    for path, expected in p['evidence_sha256'].items():
        if digest(committed(Path(path))) != expected:
            raise ValueError(f'changed evidence or driver: {path}')
    for path, expected in p['support_sha256'].items():
        if digest(Path(path).read_bytes()) != expected:
            raise ValueError(f'changed local support: {path}')
    if tuple(p['arms']) != ARMS or len(p['cases']) != 4:
        raise ValueError('incomplete panel')
    if any(version(k) != v for k, v in p['versions'].items()):
        raise ValueError('comparator stack differs from protocol')
    return p


def stage(root, p, key):
    # No imports from the benchmark/evaluation drivers in this process.
    import h5py
    import requests
    import dandi_supplement as transport
    from gensort.contracts import Block, Clock
    from gensort.inference.wideband import spike_band

    class ExactRanges(transport._Asset):
        def readinto(self, buffer):
            # Never round a request out to neighbouring NWB pages.
            if not len(buffer) or self.pos >= transport.SIZE:
                return 0
            transport.PAGE = len(buffer)
            self.pages.clear()
            data = self._page(self.pos)
            buffer[:len(data)] = data
            self.pos += len(data)
            return len(data)

    if (EVALUATORS | {'independent_eval', 'paired_v4'}).intersection(sys.modules):
        raise ValueError('evaluator imported during staging')
    a = p['cases'][key]
    transport.URL, transport.ETAG, transport.SIZE = a['url'], a['etag'], a['size']
    transport.BUDGET = 96 * 2**20
    with requests.Session() as session:
        session.trust_env = False
        with ExactRanges(session) as reader, h5py.File(reader, 'r') as f:
            g = f['acquisition/ElectricalSeries']
            data, start, columns = g['data'], g['starting_time'], g['electrodes'][:]
            if (f['general/session_id'][()].decode() != a['session'] or start[()] != a['start']
                    or start.attrs['rate'] != a['rate'] or 'timestamps' in g or 'channel_conversion' in g
                    or list(data.shape) != a['shape'] or str(data.dtype) != a['dtype']
                    or any(data.attrs[k] != a[k] for k in ('unit', 'offset', 'conversion'))
                    or not np.array_equal(columns, np.arange(data.shape[1]))):
                raise ValueError('unexpected acquisition, clock, scaling or channel order')
            electrodes = f['general/extracellular_ephys/electrodes']
            xyz = np.column_stack([electrodes[axis][:][columns] for axis in 'xyz'])
            raw = data[:900000]
    n, d = raw.shape
    if n != 900000 or not np.isfinite(xyz[:, :2]).all():
        raise ValueError('incomplete voltage or probe coordinates')
    source = Block(Clock(key, 'adc', n, 0., a['rate']), 0, tuple(map(str, range(d))),
                   tuple(str(i//4) for i in range(d)), raw, np.ones_like(raw, dtype=bool),
                   (a['conversion']*1e6,)*d, (a['offset']*1e6,)*d)
    raw_hash = digest(raw)
    receipt = dict(key=key, session=a['session'], bytes=reader.fetched, raw=raw_hash,
                   source_sha256=raw_hash, voltage_sha256=digest(spike_band(source).raw),
                   xyz_sha256=digest(xyz), finite_xyz=np.isfinite(xyz).sum(axis=0).tolist())
    with (root/f'{key}.npz').open('xb') as out:
        np.savez(out, raw=raw, xyz=xyz, receipt=json.dumps(receipt))
    return receipt


def kilosort(path, options):
    import torch
    from kilosort import run_kilosort

    templates = Path(os.environ['KILOSORT_LOCAL_DOWNLOADS_PATH'])/'wTEMP.npz'
    if digest(templates.read_bytes()) != options['templates_sha256']:
        raise ValueError('wrong universal templates')
    with tempfile.TemporaryDirectory() as tmp:
        binary, results = Path(tmp)/'voltage.bin', Path(tmp)/'results'
        with np.load(path, allow_pickle=False) as z:
            xy = z['xyz'][:, :2].astype(np.float32)
            z['raw'].tofile(binary)
        n = len(xy)
        probe = dict(chanMap=np.arange(n, dtype=np.int32), xc=xy[:, 0], yc=xy[:, 1],
                     kcoords=np.zeros(n, dtype=np.int32), n_chan=n)
        run_kilosort(dict(options['settings']), probe=probe, filename=binary, results_dir=results,
                     data_dtype='int16', device=torch.device('cpu'), torch_thread_lim=1)
        ticks = np.load(results/'spike_times.npy').ravel()/2
        labels = np.load(results/'spike_clusters.npy').ravel()
    keep = (ticks >= 150) & (ticks < 449850)
    return {str(k): ticks[keep & (labels == k)].tolist() for k in np.unique(labels[keep])}


def voltage(root, key, asset):
    import paired_v4
    block, receipt = paired_v4.voltage(root, key, asset)
    if receipt['raw'] != receipt['source_sha256'] or receipt['voltage'] != receipt['voltage_sha256']:
        raise ValueError('staging hash mismatch')
    return block, receipt


def header(p, arm, receipt):
    return dict(arm=arm, input=receipt, candidate=p['candidate'], versions=p['versions'],
                options=p['options'][arm], protocol_sha256=digest(PROTOCOL.read_bytes()))


def predict(root, p, key, arm, replay):
    import paired_v4 as v4
    if arm not in ARMS or replay not in ('1', '2'):
        raise ValueError('unregistered prediction')
    if any(p['options'][k] != v for k, v in v4.OPTIONS_BY_ARM.items()):
        raise ValueError('comparator options changed')
    block, receipt = voltage(root, key, p['cases'][key])
    if (block.start, block.stop, block.clock.rate_hz) != (150, 449850, 15000.):
        raise ValueError('unexpected analysis window')
    if arm == 'production':
        trains, _, _ = v4.explicit(block)
    elif arm == 'kilosort4':
        trains = kilosort(root/f'{key}.npz', p['options'][arm])
    else:
        trains = (v4.lupin if arm == 'lupin' else v4.comparator)(block)
    if digest(block.raw) != receipt['voltage'] or EVALUATORS.intersection(sys.modules):
        raise ValueError('mutated input or imported evaluator')
    row = dict(header(p, arm, receipt), trains=trains)
    payload = json.dumps(row, sort_keys=True, allow_nan=False).encode()
    with (root/f'{key}-{arm}-{replay}.json').open('xb') as out:
        out.write(payload)
    return dict(key=key, arm=arm, replay=replay, sha256=digest(payload))


def verify(root, p):
    sessions, rows = {}, {}
    for key, asset in p['cases'].items():
        block, receipt = voltage(root, key, asset)
        del block
        rows[key] = {}
        sessions[key] = dict(input=receipt, arms={})
        for arm in ARMS:
            a, b = [root/f'{key}-{arm}-{i}.json' for i in (1, 2)]
            payload = a.read_bytes()
            if a.samefile(b) or payload != b.read_bytes():
                raise ValueError(f'replay mismatch: {key} {arm}')
            row = json.loads(payload)
            rows[key][arm] = row.pop('trains')
            if row != header(p, arm, receipt):
                raise ValueError(f'wrong input or settings: {key} {arm}')
            sessions[key]['arms'][arm] = dict(sha256=digest(payload), bytes=len(payload), replays=2)
    return dict(protocol_sha256=digest(committed(PROTOCOL)), candidate=p['candidate'],
                versions=p['versions'], sessions=sessions), rows


def metrics(times, trains):
    from autopsy_v4 import score as diagnose
    row = diagnose(times, trains)[0]
    n, m = row['reference'], row['mapped_events']
    for score in (row, row['same_mapping_05']):
        tp = score['tp']
        score.update(fn=n-tp, fp=m-tp, f1=str(Fraction(2*tp, n+m)),
                     recall=str(Fraction(tp, n)), precision=str(Fraction(tp, m)) if m else None)
    return row


def aggregate(cells):
    scores = {}
    for arm in ARMS:
        rows = [c['scores'][arm] for c in cells]
        if not rows:
            continue
        n = sum(r['reference'] for r in rows)
        m = sum(r['mapped_events'] for r in rows)
        tp = sum(r['tp'] for r in rows)
        scores[arm] = dict(reference=n, mapped_events=m, tp=tp, pooled_f1=str(Fraction(2*tp, n+m)),
                           mean_f1=str(sum(Fraction(r['f1']) for r in rows)/len(rows)))
    return dict(count=len(cells), scores=scores)


def gate(sealed):
    cells, tier, catastrophes = [], [], []
    for key, cell in sealed.items():
        if not cell['scores']:
            cell.update(identifiable=False, status='empty reference')
            continue
        cells.append(cell)
        f1 = {a: Fraction(row['f1']) for a, row in cell['scores'].items()}
        best = max(f1[a] for a in ARMS[1:])
        margin = f1['production']-best
        solvable = best >= Fraction(1, 2)
        identifiable = solvable or (cell['peak_sd'] is not None and cell['peak_sd'] >= 8)
        if identifiable:
            tier.append(cell)
        if solvable and margin <= -Fraction(1, 5):
            catastrophes.append(key)
        cell.update(identifiable=identifiable, solvable=solvable, margin=str(margin),
                    within_three_points=margin >= -Fraction(3, 100))
    full, identified = aggregate(cells), aggregate(tier)
    close = sum(c['within_three_points'] for c in tier)
    scores = full['scores']
    pooled = bool(cells) and all(Fraction(scores['production']['pooled_f1']) >=
                                 Fraction(scores[a]['pooled_f1']) for a in ARMS[1:])
    mean = bool(tier) and Fraction(identified['scores']['production']['mean_f1']) >= Fraction(7, 10)
    wins = bool(tier) and 3*close >= 2*len(tier)
    return dict(all=full, identifiable=identified, pooled_pass=pooled, mean_pass=mean,
                within_three_points=close, wins_pass=wins, catastrophic=catastrophes,
                passed=pooled and mean and wins and not catastrophes)


def score(root, p):
    seals = committed(SEALS)
    manifest, rows = verify(root, p)
    if manifest != json.loads(seals):
        raise ValueError('complete matrix must match the committed seals')
    import paired_v4 as v4
    sealed = {}
    for key, arms in rows.items():
        asset = p['cases'][key]
        block, receipt = voltage(root, key, asset)
        if receipt != manifest['sessions'][key]['input']:
            raise ValueError('voltage changed after verification')
        ref, count = v4.reference(asset)
        (unit, times), = ref.items()  # One patched neuron per Boyden recording.
        scores = {a: metrics(times, tr) for a, tr in arms.items()} if len(times) else {}
        sealed[key] = dict(unit=unit, reference_bytes=count, scores=scores, **v4.snr(block, ref)[unit])
    result = gate(sealed)
    track_a = json.loads(committed(Path('verification/kiasort_public_audit.json')))
    return dict(candidate=p['candidate'], protocol_sha256=manifest['protocol_sha256'],
                seal_commit=v4.git('log', '-1', '--format=%H', '--', str(SEALS)).decode().strip(),
                seals_sha256=digest(seals), sealed=sealed, gate=result, track_a=track_a['decision'],
                ship=result['passed'] and track_a['track_a_pass'] is True)


if __name__ == '__main__':
    action, folder, *args = sys.argv[1:]
    plan, root = protocol(), Path(folder)
    if action == 'stage':
        result = stage(root, plan, *args)
    else:
        import torch
        from paired_v3 import verify_solver
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        verify_solver(plan['candidate'])
        if action == 'seal':
            result = verify(root, plan)[0]
        else:
            result = {'predict': predict, 'score': score}[action](root, plan, *args)
    print(json.dumps(result, indent=2, allow_nan=False))
