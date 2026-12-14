"""ADR-28. Commit protocol → voltage only → two replays → commit matrix → references."""
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import requests
import torch

import dandi_supplement as transport
from benchmark_cpu import explicit, lupin, LUPIN
from candidate_trace import coverage_count, source
from frozen_comparison import comparator, OPTIONS
from gensort.inference import wideband
from paired_v3 import committed, evaluate, git, verify_solver


PROTOCOL = Path('verification/sealed_paired_v4_protocol.json')
SEALS = Path('verification/sealed_paired_v4_seals.json')
CONTROLS = Path('verification/production_precision_v4.json')
ARMS = ('baseline_5cfac5f', 'production', 'mountainsort5', 'lupin')
OPTIONS_BY_ARM = dict(mountainsort5=OPTIONS, lupin=LUPIN)


def protocol():
    p = json.loads(committed(PROTOCOL))
    if sha256(committed(Path('scripts/paired_v4.py'))).hexdigest() != p['runner_sha256']:
        raise ValueError('runner differs from the preregistration')
    if tuple(p['arms']) != ARMS or len(p['cases']) != 4 or p['options'] != OPTIONS_BY_ARM:
        raise ValueError('incomplete or incompatible protocol')
    return p


@contextmanager
def recording(asset, *, scoring=False):
    transport.URL, transport.ETAG, transport.SIZE = asset['url'], asset['etag'], asset['size']
    transport.PAGE = 262144 if scoring else 2**21
    transport.BUDGET = (8 if scoring else 96)*2**20
    with requests.Session() as session:
        session.trust_env = False
        with transport._Asset(session) as reader, h5py.File(reader, 'r') as f:
            if f['general/session_id'][()].decode() != asset['session']:
                raise ValueError('session mismatch')
            yield f, reader


def stage(root, key):
    asset = protocol()['cases'][key]
    with recording(asset) as (f, reader):
        g = f['acquisition/ElectricalSeries']
        data = g['data']
        start = g['starting_time']
        columns = g['electrodes'][:]
        if (start[()] != 0 or start.attrs['rate'] != 30000 or 'timestamps' in g or 'channel_conversion' in g
                or data.attrs['unit'] != 'volts' or list(data.shape) != asset['shape']
                or str(data.dtype) != asset['dtype'] or data.attrs['conversion'] != asset['conversion']
                or data.attrs['offset'] != asset['offset'] or not np.isfinite(asset['conversion'])
                or asset['conversion'] <= 0 or not np.isfinite(asset['offset'])
                or len(columns) < 8 or not np.array_equal(columns, np.arange(data.shape[1]))):
            raise ValueError('unexpected clock, channel order or voltage scaling')
        electrodes = f['general/extracellular_ephys/electrodes']
        xyz = np.column_stack([electrodes[axis][:][columns] for axis in 'xyz'])
        raw = data[:900000]
        if len(raw) != 900000:
            raise ValueError('short acquisition')
    receipt = dict(key=key, session=asset['session'], bytes=reader.fetched, raw=sha256(raw).hexdigest(),
                   xyz_sha256=sha256(xyz).hexdigest(), finite_xyz=np.isfinite(xyz).sum(axis=0).tolist())
    with (root/f'{key}.npz').open('xb') as out:
        np.savez(out, raw=raw, xyz=xyz, receipt=json.dumps(receipt))
    return receipt


def voltage(root, key, asset):
    with np.load(root/f'{key}.npz', allow_pickle=False) as z:
        raw, xyz, receipt = z['raw'], z['xyz'], json.loads(str(z['receipt']))
    if (receipt['key'] != key or receipt['session'] != asset['session'] or raw.shape != (900000, asset['shape'][1])
            or sha256(raw).hexdigest() != receipt['raw'] or sha256(xyz).hexdigest() != receipt['xyz_sha256']):
        raise ValueError('changed staging data')
    # File order defines proposal neighborhoods. Coordinates are metadata, not distances.
    b = wideband.spike_band(source(raw, key, asset['rate'], asset['conversion']*1e6, asset['offset']*1e6))
    return b, dict(receipt, voltage=sha256(b.raw).hexdigest())


def revision(plan, arm):
    return plan['baseline'] if arm == ARMS[0] else plan['candidate']


def predict(root, key, arm, replay):
    p = protocol()
    if arm not in ARMS or replay not in ('1', '2'):
        raise ValueError('unregistered prediction')
    rev = revision(p, arm)
    verify_solver(rev)
    package = Path(wideband.__file__).resolve().parents[1]
    for path, digest in p['support_sha256'].items():
        if sha256((package/Path(path).relative_to('src/gensort')).read_bytes()).hexdigest() != digest:
            raise ValueError(f'changed local support: {path}')
    block, receipt = voltage(root, key, p['cases'][key])
    audit = {}
    if arm == 'mountainsort5':
        pred = comparator(block)
    elif arm == 'lupin':
        pred = lupin(block)
    else:
        pred, audit, _ = explicit(block)
    if sha256(block.raw).hexdigest() != receipt['voltage'] or {'gensort.evaluation','gensort.synthetic',
            'gensort.reference_scores'}.intersection(sys.modules):
        raise ValueError('mutated input or imported evaluator')
    versions = {k:version(k) for k in ('numpy','scipy','torch','numba','llvmlite','scikit-learn',
                                        'isosplit5','mountainsort5','spikeinterface')}
    row = dict(input=receipt, revision=rev, arm=arm, start=block.start, stop=block.stop,
               rate=block.clock.rate_hz, versions=versions, options=OPTIONS_BY_ARM, trains=pred, diagnostics=audit)
    payload = json.dumps(row, sort_keys=True, allow_nan=False).encode()
    with (root/f'{key}-{arm}-{replay}.json').open('xb') as out:
        out.write(payload)
    return dict(key=key, arm=arm, replay=replay, sha256=sha256(payload).hexdigest())


def verify(root, plan):
    sessions = {}
    manifest = dict(protocol_sha256=sha256(committed(PROTOCOL)).hexdigest(), candidate=plan['candidate'],
                    baseline=plan['baseline'], sessions=sessions)
    rows = {}
    for key, asset in plan['cases'].items():
        rows[key] = {}
        block, receipt = voltage(root, key, asset)
        del block
        entry = sessions[key] = dict(input=receipt, arms={})
        for arm in ARMS:
            a, b = [root/f'{key}-{arm}-{i}.json' for i in (1, 2)]
            data = a.read_bytes()
            if a.samefile(b) or data != b.read_bytes():
                raise ValueError(f'replay mismatch: {key} {arm}')
            row = json.loads(data)
            if (row['input'] != receipt or row['arm'] != arm or row['revision'] != revision(plan, arm)
                    or row['options'] != OPTIONS_BY_ARM or row['versions'] != manifest.setdefault('versions', row['versions'])
                    or (row['start'], row['stop'], row['rate']) != (150,449850,15000.)):
                raise ValueError('incompatible replays')
            rows[key][arm] = row
            entry['arms'][arm] = dict(sha256=sha256(data).hexdigest(), bytes=len(data), replays=2)
    return manifest, rows


def reference(asset):
    with recording(asset, scoring=True) as (f, reader):
        if f['timestamps_reference_time'][()] != f['session_start_time'][()]:
            raise ValueError('reference origin mismatch')
        table = f['units']
        ids = table['id'][:]
        cuts = np.r_[0, table['spike_times_index'][:].astype(int)]
        if len(cuts) != len(ids)+1 or np.any(np.diff(cuts)<0) or cuts[-1] != len(table['spike_times']):
            raise ValueError('invalid reference index')
        ref = {}
        for i, name in enumerate(ids):
            times = table['spike_times'][cuts[i]:cuts[i+1]]*15000.
            if not np.isfinite(times).all() or np.any(np.diff(times)<0) or str(name) in ref:
                raise ValueError('invalid references')
            ref[str(name)] = times[(times >= 150) & (times < 449850)]
    return ref, reader.fetched


def snr(block, ref):
    from bio_diagnosis import snippets
    scale = np.median(abs(block.raw), axis=0)/.67448975
    if np.any(scale <= 0):
        raise ValueError('undefined voltage scale')
    out = {}
    for key, times in ref.items():
        complete = times[(times >= block.start+8) & (times < block.stop-9)]
        peak = None
        if len(complete):
            peak = float(np.max(abs(snippets(block, complete).mean(axis=0))/scale))
        out[key] = dict(peak_sd=peak, triggers=len(complete), reference_sha256=sha256(times).hexdigest())
    return out


def f1(cells):
    return Fraction(2*sum(c['tp'] for c in cells), sum(c['reference']+c['mapped_events'] for c in cells))


def gate(sealed, checks):
    cells = {arm:[] for arm in ARMS}
    tier, close, catastrophic = [], 0, []
    for key, session in sealed.items():
        for unit, info in session['cells'].items():
            row = {arm:session['scores'][arm]['cells'][unit] for arm in ARMS}
            if not row['production']['reference']:
                info.update(identifiable=False, status='empty reference')
                continue
            for arm in ARMS:
                cells[arm].append(row[arm])
            scores = {arm:f1([row[arm]]) for arm in ARMS}
            best = max(scores['mountainsort5'], scores['lupin'])
            margin = scores['production']-best
            solvable = best >= Fraction(1,2)
            identifiable = solvable or (info['peak_sd'] is not None and info['peak_sd'] >= 8)
            if identifiable:
                tier.append(scores['production'])
                close += int(margin >= -Fraction(3,100))
            if solvable and margin <= -Fraction(1,5):
                catastrophic.append([key,unit])
            info.update(identifiable=identifiable, solvable=solvable, margin=float(margin),
                        within_three_points=margin >= -Fraction(3,100))
    pooled = {arm:f1(rows) for arm,rows in cells.items() if rows}
    mean = sum(tier)/len(tier) if tier else None
    pooled_pass = bool(pooled) and pooled['production'] >= max(pooled['mountainsort5'], pooled['lupin'])
    tier_pass = mean is not None and mean >= Fraction(7,10) and 3*close >= 2*len(tier)
    all_pass = pooled_pass and not catastrophic and all(checks[k] is True for k in ('review','noise','ring','regression'))
    return dict(pooled_f1={k:float(v) for k,v in pooled.items()}, pooled_pass=pooled_pass,
                catastrophic=catastrophic, checks=checks, all_pass=all_pass, identifiable=len(tier),
                mean_f1=float(mean) if mean is not None else None, within_three_points=close,
                identifiable_pass=tier_pass, ship=all_pass and tier_pass)


def score(root, p):
    seals = committed(SEALS)
    manifest, rows = verify(root, p)
    if manifest != json.loads(seals):
        raise ValueError('complete matrix must match the committed seals')
    controls = json.loads(committed(CONTROLS))
    if controls['candidate'] != manifest['candidate'] or sha256(committed(CONTROLS)).hexdigest() != p['controls_sha256']:
        raise ValueError('wrong regression candidate')
    sealed = {}
    for key, arms in rows.items():
        asset = p['cases'][key]
        block, receipt = voltage(root, key, asset)
        if receipt != manifest['sessions'][key]['input']:
            raise ValueError('changed voltage after verification')
        ref, count = reference(asset)
        results = {}
        for arm, row in arms.items():
            results[arm] = evaluate(ref, row)
            combined = sorted(t for train in row['trains'].values() for t in train)
            for unit, times in ref.items():
                cell = results[arm]['cells'][unit]
                ceiling = coverage_count(times, combined, 3.)
                cell.update(any_train=ceiling, extra_over_mapped=ceiling-cell['tp'])
        sealed[key] = dict(reference_bytes=count, cells=snr(block, ref), scores=results)
    return dict(candidate=p['candidate'], baseline=p['baseline'], seals_sha256=sha256(seals).hexdigest(),
                seal_commit=git('log','-1','--format=%H','--',str(SEALS)).decode().strip(),
                protocol_sha256=manifest['protocol_sha256'], sealed=sealed, gate=gate(sealed, controls['release_checks']))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action, folder, *args = sys.argv[1:]
    root = Path(folder)
    if action == 'seal':
        result = verify(root, protocol())[0]
    elif action == 'score':
        result = score(root, protocol())
    else:
        result = {'stage':stage, 'predict':predict}[action](root, *args)
    print(json.dumps(result, indent=2, allow_nan=False))
