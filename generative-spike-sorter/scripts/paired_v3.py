"""Predeclared v3: pinned voltage, independent processes, committed seals, then Units."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import requests
import torch

import dandi_supplement as transport
from benchmark_cpu import explicit, lupin, LUPIN
from candidate_trace import source
from frozen_comparison import comparator, OPTIONS
from gensort.inference import wideband
from real_qualification import metrics


PROTOCOL = Path('verification/sealed_paired_v3_protocol.json')
SEALS = Path('verification/sealed_paired_v3_seals.json')
PLAN = json.loads(PROTOCOL.read_bytes())
BASE = '570a730bcfab952a41f683e91517670375e8f9b104a4c35b3e387a7a028c5113'
SESSIONS = {'m15': 'paired_english/m15_190315_145422',
            'm52': 'paired_english/m52_190731_145204_cell1',
            'boyden419': 'paired_boyden32c/419_1_7'}


def git(*args):
    return subprocess.check_output(['git', *args])


def committed(path):
    content = git('show', f'HEAD:./{path}')
    if path.read_bytes() != content:
        raise ValueError(f'uncommitted {path}')
    return content


@contextmanager
def recording(key, *, scoring=False):
    asset = PLAN['cases'][key]
    transport.URL, transport.SIZE, transport.ETAG = asset['url'], asset['size'], asset['etag']
    transport.PAGE = 262144 if scoring else 2**21
    transport.BUDGET = (8 if scoring else 96)*2**20
    with requests.Session() as session:
        session.trust_env = False
        with transport._Asset(session) as reader, h5py.File(reader, 'r') as f:
            if f['general/session_id'][()].decode() != SESSIONS[key]:
                raise ValueError('wrong session')
            yield f, reader


def stage(root, key):
    committed(PROTOCOL)
    with recording(key) as (f, reader):
        g = f['acquisition/ElectricalSeries']
        data = g['data']
        if (g['starting_time'][()] != 0 or g['starting_time'].attrs['rate'] != 30000
                or 'timestamps' in g or 'channel_conversion' in g or data.attrs['unit'] != 'volts'
                or data.attrs['conversion'] != 1. or data.attrs['offset'] != 0.
                or not np.array_equal(g['electrodes'][:], np.arange(32))):
            raise ValueError('unrecognized acquisition clock, scale or electrode order')
        raw = data[:900000]
        if raw.shape != (900000, 32) or raw.dtype != np.int16:
            raise ValueError('expected 30 s, 32 channels of int16')
    with (root/f'{key}.npy').open('xb') as out:
        np.save(out, raw, allow_pickle=False)
    receipt = dict(key=key, session=SESSIONS[key], bytes=reader.fetched, raw=sha256(raw).hexdigest())
    with (root/f'{key}.json').open('x') as out:
        json.dump(receipt, out, sort_keys=True)
    return receipt


def verify_solver(revision):
    # The export used for the baseline has no .git of its own. Check every
    # tracked numerical module against the named commit, not a branch label.
    package = Path(wideband.__file__).resolve().parents[1]
    files = git('ls-tree', '-r', '--name-only', revision, '--', 'src/gensort').decode().splitlines()
    if 'src/gensort/inference/footprint.py' not in files:
        raise ValueError('missing solver tree')
    for path in files:
        if path.endswith('.py') and (package/Path(path).relative_to('src/gensort')).read_bytes() != git('show', f'{revision}:./{path}'):
            raise ValueError(f'wrong solver code: {path}')


def predict(root, key, arm, replay, candidate):
    if key not in PLAN['cases'] or arm not in PLAN['arms'] or replay not in ('1', '2'):
        raise ValueError('unregistered prediction')
    revision = BASE if arm == 'baseline_570a730' else candidate
    verify_solver(revision)
    raw = np.load(root/f'{key}.npy', mmap_mode='r', allow_pickle=False)
    digest = sha256(raw).hexdigest()
    if digest != json.loads((root/f'{key}.json').read_bytes())['raw']:
        raise ValueError('changed acquisition')
    block = wideband.spike_band(source(raw, key, 30000., 1e6, 0.))
    voltage = sha256(block.raw).hexdigest()
    audit = {}
    if arm == 'lupin':
        pred = lupin(block)
    elif arm == 'mountainsort5':
        pred = comparator(block)
    else:
        pred, audit, _ = explicit(block)
    if voltage != sha256(block.raw).hexdigest() or {'gensort.evaluation', 'gensort.synthetic', 'gensort.reference_scores'} & sys.modules.keys():
        raise ValueError('voltage mutation or evaluator import')
    row = dict(key=key, raw=digest, voltage=voltage, arm=arm, revision=revision,
               start=block.start, stop=block.stop, rate=block.clock.rate_hz,
               trains=pred, diagnostics=audit, options=dict(lupin=LUPIN, mountainsort5=OPTIONS),
               versions={p:version(p) for p in ('numpy','scipy','torch','numba','llvmlite',
                                                'scikit-learn','isosplit5','mountainsort5','spikeinterface')})
    payload = json.dumps(row, sort_keys=True, allow_nan=False).encode()
    with (root/f'{key}-{arm}-{replay}.json').open('xb') as out:
        out.write(payload)
    return dict(key=key, arm=arm, replay=replay, sha256=sha256(payload).hexdigest())


def verify(root, candidate):
    manifest = dict(protocol_sha256=sha256(committed(PROTOCOL)).hexdigest(), baseline=BASE,
                    candidate=candidate, options=dict(lupin=LUPIN, mountainsort5=OPTIONS), sessions={})
    rows = {}
    for key in PLAN['cases']:
        receipt = json.loads((root/f'{key}.json').read_bytes())
        entry = manifest['sessions'][key] = dict(receipt, arms={})
        rows[key] = {}
        for arm in PLAN['arms']:
            a, b = [root/f'{key}-{arm}-{i}.json' for i in (1, 2)]
            payload = a.read_bytes()
            if a.samefile(b) or payload != b.read_bytes():
                raise ValueError(f'replay mismatch: {key} {arm}')
            row = json.loads(payload)
            if (row['key'] != key or row['arm'] != arm or row['raw'] != receipt['raw']
                    or row['revision'] != (BASE if arm == 'baseline_570a730' else candidate)
                    or row['voltage'] != entry.setdefault('voltage', row['voltage'])
                    or row['options'] != manifest['options']
                    or row['versions'] != manifest.setdefault('versions', row['versions'])
                    or (row['start'], row['stop'], row['rate']) != (150, 449850, 15000.)):
                raise ValueError('incompatible replays')
            digest = sha256(payload).hexdigest()
            entry['arms'][arm] = dict(sha256=digest, bytes=len(payload), replays=2)
            rows[key][arm] = row
    return manifest, rows


def evaluate(ref, row):
    from gensort.evaluation import _match_times
    pred, audit = row['trains'], row['diagnostics']
    mapping = metrics(ref, pred, row['rate'])['mapping'] if any(map(len, ref.values())) else {}
    cells = {}
    for k, times in ref.items():
        train = np.asarray(pred.get(mapping.get(k), []))
        pairs = _match_times(times, train, row['rate']*.0002)
        n, m, tp = len(times), len(train), len(pairs)
        errors = [abs(times[i]-train[j])*1e6/row['rate'] for i, j in pairs]
        cells[k] = dict(mapping=mapping.get(k), reference=n, mapped_events=m, tp=tp, fn=n-tp,
                        mapped_precision=tp/m if m else None, recall=tp/n if n else None,
                        mapped_f1=2*tp/(n+m) if n else None,
                        median_us=float(np.median(errors)) if tp else None)
    return dict(cells=cells, trains=len(pred), events=sum(map(len,pred.values())),
                **{k:audit.get(k) for k in ('ambiguous_events', 'ambiguous_components', 'components',
                                           'abstention_rate', 'ambiguity_rate', 'truncated')})


def score(root):
    # Verify the complete matrix before the first reference read, even when
    # the mismatching arm belongs to the last recording.
    seals = committed(SEALS)
    frozen = json.loads(seals)
    manifest, rows = verify(root, frozen['candidate'])
    if manifest != frozen:
        raise ValueError('prediction matrix differs from the committed seals')
    output = dict(seals_sha256=sha256(seals).hexdigest(), candidate=frozen['candidate'], sealed={})
    for key, arms in rows.items():
        with recording(key, scoring=True) as (f, reader):
            units = f['units']
            ids = units['id'][:]
            cuts = np.r_[0, units['spike_times_index'][:].astype(int)]
            if not len(ids) or len(cuts) != len(ids)+1 or np.any(np.diff(cuts)<0) or cuts[-1] != len(units['spike_times']):
                raise ValueError('invalid reference index')
            ref = {}
            for i, name in enumerate(ids):
                t = units['spike_times'][cuts[i]:cuts[i+1]]*15000.
                if not np.isfinite(t).all() or np.any(np.diff(t)<0) or str(name) in ref:
                    raise ValueError('invalid reference times or unit IDs')
                ref[str(name)] = t[(t>=150)&(t<449850)]
        output['sealed'][key] = dict(reference_bytes=reader.fetched,
                                     scores={arm:evaluate(ref, row) for arm, row in arms.items()})
    return output


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action, folder, *args = sys.argv[1:]
    root = Path(folder)
    if action == 'seal':
        result = verify(root, *args)[0]
    else:
        result = {'stage':stage, 'predict':predict, 'score':score}[action](root, *args)
    print(json.dumps(result, indent=2, allow_nan=False))
