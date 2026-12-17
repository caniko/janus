"""Synthetic writer outputs and reference ticks only. No recording access."""
from argparse import Namespace
from hashlib import sha256
import json
import sys

import h5py
import numpy as np
import pytest

from scripts import check_adr32 as gate
from scripts.kiasort_handoff import export_kiasort as export
from scripts.kiasort_handoff import ingest_kiasort as ingest


def metadata(asset, run, count):
    return dict(key=asset['key'], source_sha256=asset['source_sha256'], xyz_sha256=asset['xyz_sha256'],
                kiasort_commit=ingest.PIN, kiasort_git_sha=ingest.PIN, profile='adr33_30_chunks',
                sample_rate_hz=30000, reference_access=False, wall_seconds=run + 0.5,
                replay_id=f'00000000-0000-4000-8000-{run:012d}', matlab_version='24.2.0.3361896 (R2024b) Update 10',
                python_version='3.10.22', umap_version='0.5.12',
                writer=dict(completed=True, spike_idx=count, unifiedLabels=count),
                overrides=dict(numChannels=asset['channels'], samplingFrequency=30000, dataType='int16',
                               useGPU=False, parallelProcessing=False, umapSeed=0, numSampleChunks=30))


def export_recording(folder, asset, run):
    out = folder / asset['key']
    sorted_dir = out / 'RES_Sorted'
    sorted_dir.mkdir(parents=True)
    count = {'boyden509': 0, 'm108': 1_000_000}.get(asset['key'], 2)
    if count:
        # Only two retained samples; the remaining rows are negative-label noise.
        for name, fill, values in [('spike_idx', 1, [1, 301]), ('unifiedLabels', -1, [0, 0])]:
            with h5py.File(sorted_dir / f'{name}.h5', 'w') as f:
                data = f.create_dataset(name, (count,), dtype='i4', fillvalue=fill, chunks=True)
                data[:2] = values
    return export.export_row(out, json.dumps(metadata(asset, run, count)))


@pytest.fixture(scope='module')
def replays(tmp_path_factory):
    root = tmp_path_factory.mktemp('replays')
    assets = json.loads(ingest.OPENED.read_bytes())
    assert len(assets) == 16
    paths = []
    for run in (1, 2):
        folder = root / f'replay{run}'
        rows = [export_recording(folder, asset, run) for asset in assets]
        path = folder / 'handoff.json'
        path.write_text('[' + ','.join(rows) + ']\n')
        paths.append(path)
    return paths


@pytest.fixture
def opened(tmp_path, monkeypatch):
    # Exercise the real reference digest check and scorer with local synthetic ticks.
    ticks = np.array([150], dtype='<i8')
    digest = sha256(ticks.data).hexdigest()
    for key in ingest.REFERENCES:
        np.save(tmp_path / f'{key}-opened.npy', ticks)
        monkeypatch.setitem(ingest.REFERENCES, key, (tmp_path, digest))
    monkeypatch.setattr(sys, 'path', sys.path.copy())

    def run(path):
        out = tmp_path / f'{path.parent.name}.json'
        monkeypatch.setattr(sys, 'argv', ['ingest_kiasort.py', str(path), '--mode', 'opened', '--out', str(out)])
        ingest.main()
        return json.loads(out.read_bytes())

    return run


def official(runs):
    policy = json.loads((gate.ROOT / 'planning/state.json').read_bytes())['release_policy']['kiasort']
    manifest = ingest.OPENED.read_bytes()
    return gate._official(runs, policy, sha256(manifest).hexdigest(), json.loads(manifest))


def test_opened_dual_replay(replays, opened):
    export.compare_replays(*replays)
    runs = [opened(path) for path in replays]
    for path, run in zip(replays, runs):
        assert run['archive_sha256'] == sha256(path.read_bytes()).hexdigest()
        trains = {row['key']: row['trains'] for row in json.loads(path.read_bytes())}
        assert run['trains_sha256'] == sha256(json.dumps(trains, sort_keys=True).encode()).hexdigest()
        empty = run['receipts']['boyden509']
        assert empty['writer'] == dict(completed=True, spike_idx=0, unifiedLabels=0)
        assert empty['zero_units'] == dict(kind='writer_empty', rows=0)
        assert trains['boyden509'] == {}
        assert run['receipts']['m108']['writer'] == dict(completed=True, spike_idx=1_000_000, unifiedLabels=1_000_000)
    scores = official(runs)
    assert scores is not None
    assert scores['boyden509']['events'] == 0
    assert scores['m108']['tp'] == 1


def test_different_raw_trains_with_identical_scores(replays, opened, tmp_path):
    first, second = replays
    rows = json.loads(second.read_bytes())
    rows[0]['trains']['u0'][0] = 1  # Both 0 and 1 are outside the scoring crop.
    changed = tmp_path / 'handoff.json'
    changed.write_text(json.dumps(rows))
    runs = [opened(first), opened(changed)]
    assert runs[0]['scores'] == runs[1]['scores']
    assert runs[0]['trains_sha256'] != runs[1]['trains_sha256']
    with pytest.raises(ValueError, match='different official replays'):
        official(runs)


@pytest.mark.parametrize('field', ['spike_idx', 'unifiedLabels'])
def test_scientific_notation_writer_count(replays, tmp_path, field):
    archive = tmp_path / 'handoff.json'
    archive.write_bytes(replays[0].read_bytes().replace(f'"{field}":1000000'.encode(), f'"{field}":1e+06'.encode()))
    with pytest.raises(ValueError, match='writer counts'):
        ingest.ingest(Namespace(mode='opened', archive=archive, manifest=None))


def test_positive_fileless_count(replays, tmp_path):
    rows = json.loads(replays[0].read_bytes())
    row = next(r for r in rows if r['key'] == 'boyden509')
    row['writer'].update(spike_idx=1, unifiedLabels=1)
    archive = tmp_path / 'handoff.json'
    archive.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='boyden509: invalid zero-unit count'):
        ingest.ingest(Namespace(mode='opened', archive=archive, manifest=None))
    (tmp_path / 'RES_Sorted').mkdir()
    with pytest.raises(ValueError, match='missing final HDF5 pair'):
        export.export_row(tmp_path, json.dumps({k: v for k, v in row.items() if k not in ('trains', 'zero_units')}))


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    asset = dict(key='synthetic', source_sha256='a'*64, xyz_sha256='b'*64, channels=32,
                 sample_rate_hz=30000, slice=[0, 900000])
    args = Namespace(mode='sealed', manifest=tmp_path / 'manifest.json', archive=tmp_path / 'handoff.json',
                     out=tmp_path / 'out.json')
    args.manifest.write_text(json.dumps([asset]))
    args.archive.write_text(json.dumps([dict(metadata(asset, 1, 1), trains={'u0': [301]})]))
    state = json.loads((ingest.ROOT / 'planning/state.json').read_bytes())
    (tmp_path / 'planning').mkdir()
    monkeypatch.setattr(ingest, 'ROOT', tmp_path)
    panel = dict(status='UNFROZEN', panel_id='synthetic-v6', protocol_sha256='c'*64)
    approval = dict(decision='ADR-999', status='approved', pin=ingest.PIN, profile='adr33_30_chunks',
                    panel_id=panel['panel_id'], protocol_sha256=panel['protocol_sha256'],
                    manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest())

    def run(panel_status='UNFROZEN', opened_only=False, **changes):
        state['pre_seal_v6'] = dict(panel, status=panel_status)
        if not opened_only:
            state['release_policy']['kiasort']['sealed_authorization'] = approval | changes
        (tmp_path / 'planning/state.json').write_text(json.dumps(state))
        return ingest.ingest(args)

    return run


@pytest.mark.parametrize('status', ['FROZEN', 'UNKNOWN'])
def test_freeze_overrides_sealed_approval(sealed, status):
    with pytest.raises(ValueError, match='sealed v6 is frozen'):
        sealed(panel_status=status)


def test_unfrozen_opened_approval_is_insufficient(sealed):
    with pytest.raises(ValueError, match='ADR-33 is opened-only'):
        sealed(opened_only=True)


@pytest.mark.parametrize('change', [dict(decision='ADR-33'), dict(panel_id='other'), dict(pin='0'*40),
                                    dict(profile='defaults'), dict(protocol_sha256='0'*64),
                                    dict(manifest_sha256='0'*64), dict(status='proposed')])
def test_sealed_approval_bindings(sealed, change):
    with pytest.raises(ValueError, match='sealed.*approval'):
        sealed(**change)


def test_explicit_sealed_approval_stages_only(sealed):
    result = sealed()
    assert result['ticks_15khz'] == {'synthetic': {'u0': [150.5]}}
    assert 'scores' not in result


def test_sealed_rejects_uppercase_opened_source_digest(tmp_path, monkeypatch):
    opened_m108 = next(a for a in json.loads(ingest.OPENED.read_bytes()) if a['key'] == 'm108')
    asset = dict(key='anon01', source_sha256=opened_m108['source_sha256'].upper(), xyz_sha256='b'*64,
                 channels=32, sample_rate_hz=30000, slice=[0, 900000])
    args = Namespace(mode='sealed', manifest=tmp_path / 'manifest.json', archive=tmp_path / 'handoff.json',
                     out=tmp_path / 'out.json')
    args.manifest.write_text(json.dumps([asset]))
    args.archive.write_text(json.dumps([dict(metadata(asset, 1, 1), trains={'u0': [301]})]))
    state = json.loads((ingest.ROOT / 'planning/state.json').read_bytes())
    (tmp_path / 'planning').mkdir()
    monkeypatch.setattr(ingest, 'ROOT', tmp_path)
    panel = dict(status='UNFROZEN', panel_id='synthetic-v6', protocol_sha256='c'*64)
    state['pre_seal_v6'] = panel
    state['release_policy']['kiasort']['sealed_authorization'] = dict(
        decision='ADR-999', status='approved', pin=ingest.PIN, profile='adr33_30_chunks',
        panel_id=panel['panel_id'], protocol_sha256=panel['protocol_sha256'],
        manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest())
    (tmp_path / 'planning/state.json').write_text(json.dumps(state))
    with pytest.raises(ValueError, match='canonical lowercase SHA-256'):
        ingest.ingest(args)


def test_sealed_rejects_uppercase_xyz_digest(tmp_path, monkeypatch):
    asset = dict(key='anon02', source_sha256='a'*64, xyz_sha256='B'*64,
                 channels=32, sample_rate_hz=30000, slice=[0, 900000])
    args = Namespace(mode='sealed', manifest=tmp_path / 'manifest.json', archive=tmp_path / 'handoff.json',
                     out=tmp_path / 'out.json')
    args.manifest.write_text(json.dumps([asset]))
    args.archive.write_text(json.dumps([dict(metadata(asset, 1, 1), trains={'u0': [301]})]))
    state = json.loads((ingest.ROOT / 'planning/state.json').read_bytes())
    (tmp_path / 'planning').mkdir()
    monkeypatch.setattr(ingest, 'ROOT', tmp_path)
    panel = dict(status='UNFROZEN', panel_id='synthetic-v6', protocol_sha256='c'*64)
    state['pre_seal_v6'] = panel
    state['release_policy']['kiasort']['sealed_authorization'] = dict(
        decision='ADR-999', status='approved', pin=ingest.PIN, profile='adr33_30_chunks',
        panel_id=panel['panel_id'], protocol_sha256=panel['protocol_sha256'],
        manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest())
    (tmp_path / 'planning/state.json').write_text(json.dumps(state))
    with pytest.raises(ValueError, match='canonical lowercase SHA-256'):
        ingest.ingest(args)
