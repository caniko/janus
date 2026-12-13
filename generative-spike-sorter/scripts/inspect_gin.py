"""Verify the GIN Cheetah recording against its Git annex keys and two blind runs."""
from collections import Counter
from hashlib import md5, sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from gensort.readers import NCS


REV = 'a37923a50c504e5a519568d9c0ea88f3fc0111d8'
SOURCE = 'neuralynx/Cheetah_v5.7.4/original_data/'
URL = 'https://gin.g-node.org/NeuralEnsemble/ephy_testing_data'


def git(*args):
    return subprocess.check_output(['git', '-C', 'runs/gin-index', *args], text=True).strip()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect():
    files = git('ls-tree', '-r', '--name-only', REV, 'neuralynx').splitlines()
    inventory = Counter(str(Path(f).parent) for f in files if f.lower().endswith('.ncs'))
    paths = [Path('data/gate_a/ncs') / f'CSC{i}.ncs' for i in (1, 2, 4, 5)]
    sources = []
    for path in paths:
        key = Path(git('show', REV+':'+SOURCE+path.name)).name
        raw = path.read_bytes()
        assert key == f'MD5E-s{len(raw)}--{md5(raw).hexdigest()}.ncs'
        header = raw[:16384].decode('latin1').splitlines()
        filters = [x for x in header if x.startswith('-Dsp')]
        assert '-DspHighCutFrequency 9000' in filters and '-DspLowCutFrequency 10' in filters
        sources.append(dict(file=path.name, annex=key, sha256=sha256(raw).hexdigest(), dsp=filters))
    with NCS(paths, clock_id='gin-574', group_id='CSC') as r:
        assert r.channel_ids == ('0','1','3','4') and all(h['-InputInverted']=='True' for h in r.headers)
        assert all(rate == 32000 for _, rate, _ in r.records)
        segments = []
        previous = None
        for k, clock in r.clocks.items():
            end = clock.origin_s + clock.length / clock.rate_hz
            segments.append(dict(start_s=clock.origin_s, frames=clock.length, reason=r.reasons[k],
                                 gap_s=None if previous is None else clock.origin_s-previous))
            previous = end
        block = r.read('0', 0, 320000, r.channel_ids)
    assert all(f.closed for f in r.files) and block.raw.flags.owndata and block.valid.all()
    # Independent byte check: the first 625 synchronized records all have full valid prefixes.
    assert all(n == 512 for _, _, n in r.records[:625])
    for col, path in enumerate(paths):
        raw = np.fromfile(path, offset=16384, dtype='<i2', count=625*522).reshape(625,522)[:,10:]
        np.testing.assert_array_equal(raw, block.raw[:,col].reshape(625,512))
    np.testing.assert_array_equal(block.voltage(), block.raw * 0.030517578125)
    reports, resources = [], []
    for folder in (Path('runs/ncs-01'), Path('runs/ncs-02')):
        report = json.loads((folder/'report.json').read_text())
        segment, = report['segments']
        result = segment['result']
        resources.append({k:result.pop(k) for k in ('seconds','peak_rss_kib')})
        assert result['hashes']['raw'] == sha256(block.raw).hexdigest()
        np.testing.assert_array_equal(np.load(folder/'0/first_counts.npy'), block.raw[:128])
        proposals = folder/'0/proposals.json'
        assert digest(proposals) == result['hashes']['proposals']
        with np.load(folder/'0/arrays.npz') as arrays:
            for k, x in arrays.items():
                assert sha256(x.tobytes()).hexdigest() == result['hashes'][k]
            t = [c['sample_index'] for c in json.loads(proposals.read_text())['candidates']
                 if c['status']=='unsupported_initializer']
            features = arrays['features']
            assert len(t) == len(features) and len(set(t)) == len(np.unique(features,axis=0))
        reports.append(report)
    assert reports[0] == reports[1]
    return dict(repository=URL, revision=REV, directory=SOURCE, ncs_counts_by_directory=inventory,
                attribution='AG Neurooptics, Leibniz Institute for Neurobiology, Kentaroh Takagaki; GIN README: ODbL 1.0, individual contents CC BY-SA 4.0 link',
                selection='Excluded CSC3: 858 rail samples in first 320000. CSC is an analysis group only; physical geometry, common tetrode membership and reference unverified.',
                files=sources, polarity='Stored signed counts; InputInverted true. No additional display inversion.',
                record_count=len(r.records), acquired_seconds=sum(n/fs for _,fs,n in r.records),
                segments=segments, partial_prefixes=[n for _,_,n in r.records if n!=512],
                detached_count_and_uv_check='320000 x 4 exact after close',
                command='export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0; for id in 01 02; do .venv/bin/python scripts/discover.py --ncs data/gate_a/ncs/CSC{1,2,4,5}.ncs --clock gin-574 --group CSC --output runs/ncs-$id; done; .venv/bin/python scripts/inspect_gin.py',
                runs=resources, identical_scientific_reports=True, distinct_eligible_centers=len(set(t)),
                result=reports[0], limitation='Simultaneous detections duplicate complete multichannel windows. Unsupported initializer retained every candidate. No real unit or accuracy claim.',
                authorization='Operator Authorization: Gate A Resolution & Autonomous Loop Resume, Branch A; AUTO_ADVANCE_ON_PASS; no waiver',
                source_sha256={k:digest(Path(k)) for k in ['scripts/inspect_gin.py','scripts/discover.py','src/gensort/readers.py','src/gensort/inference/__init__.py','src/gensort/inference/native.py','requirements-linux-x86_64-cp312.lock']})


if __name__ == '__main__':
    print(json.dumps(inspect(), indent=2, allow_nan=False))
