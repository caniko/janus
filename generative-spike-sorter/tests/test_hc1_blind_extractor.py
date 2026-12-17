"""Synthetic hc-1 only. No raw-data fixture, downloader or on-disk freeze override."""
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scripts.blind_staging import extract_hc1_voltage as hc1


ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION = ROOT.parent / '.work/qualification'
V5 = QUALIFICATION / '2026-12-15-janus-v5'
DEFAULT_COMPARATORS = ROOT / 'runs/comparators'
WTEMP_SHA256 = 'cae1c96f8f4150be0a39627515750b70c4bc3548177cf487ae3c013f1ca6abd8'
SHANKS = [[0, 2, 4, 6, 8, 10], [5, 7, 3, 9, 1, 11]]
PAIR = [12, 13]
FRAMES = 80000  # KS4 whitening excludes the last batch; one 60000-frame batch is insufficient.


def _resolve_comparator_env() -> tuple[list[Path], Path]:
    override = os.environ.get('JANUS_COMPARATORS_DIR')
    candidates = [Path(override)] if override else [DEFAULT_COMPARATORS]
    for base in candidates:
        templates = base / 'templates'
        if (base / 'kilosort').is_dir() and (base / 'mountainsort5').is_dir() and (templates / 'wTEMP.npz').is_file():
            return [base], templates
    legacy = [ROOT / 'runs/ms5-stack', QUALIFICATION / '2026-12-14-bio-v3/deps', V5 / 'ks4']
    legacy_templates = V5 / 'templates'
    if all(p.is_dir() for p in legacy) and (legacy_templates / 'wTEMP.npz').is_file():
        return legacy, legacy_templates
    raise AssertionError(
        "Hash-verified comparator stack (MountainSort5 0.5.10, Numba 0.68.1, Kilosort 4.1.7) "
        "and wTEMP.npz are required. Provision with:\n"
        "  .venv/bin/python scripts/provision_comparators.py"
    )


def _xml(path, groups, **fields):
    root = ET.Element('parameters')
    acq = ET.SubElement(root, 'acquisitionSystem')
    values = dict(nBits=16, nChannels=14, samplingRate=20000, voltageRange=20,
                  amplification=1000, offset=0)
    for key, value in (values | fields).items():
        if value is not None:
            ET.SubElement(acq, key).text = str(value)
    tree = ET.SubElement(ET.SubElement(root, 'anatomicalDescription'), 'channelGroups')
    for channels in groups:
        group = ET.SubElement(tree, 'group')
        for channel in channels:
            ET.SubElement(group, 'channel', skip='0').text = str(channel)
    ET.ElementTree(root).write(path)


@pytest.fixture
def segment(tmp_path):
    archive = tmp_path / 'archive'
    archive.mkdir()
    dat = archive / 'synthetic.001.dat'
    xml = dat.with_suffix('.xml')
    np.arange(28, dtype='<i2').tofile(dat)
    _xml(xml, [*SHANKS, PAIR])
    return dat, xml, tmp_path / 'staged'


@pytest.fixture
def approved(segment, tmp_path, monkeypatch):
    # Only this in-process fixture uses a private, synthetic operator state.
    state = tmp_path / 'state.json'
    state.write_text(json.dumps({'pre_seal_v6': {'status': 'UNFROZEN'}, 'ship': False}))
    monkeypatch.setattr(hc1, 'STATE', state)
    return segment


@pytest.mark.parametrize('groups,layout', [
    (SHANKS, 'split_2x6'),
    ([list(range(12))], 'ungrouped_12_requires_wiring_map'),
])
def test_adc_projection_and_private_receipt(approved, groups, layout):
    dat, xml, out = approved
    _xml(xml, [*groups, PAIR])
    raw = np.random.default_rng(42).integers(-1000, 1001, (hc1.CHUNK_FRAMES + 1, 14), dtype='<i2')
    raw[0, :2] = [-32768, 32767]
    raw[:, 12:] = 0
    raw[[0, 19, -2, -1], 12:] = [32767, -32768]
    raw.tofile(dat)
    expected = raw[:, :12].tobytes()
    hc1.extract(dat, xml, out)
    assert {p.name for p in out.iterdir()} == {'voltage.bin', 'staging_receipt.json'}
    assert (out / 'voltage.bin').read_bytes() == expected
    receipt = json.loads((out / 'staging_receipt.json').read_text())
    assert receipt['frame_count'] == len(raw)
    assert receipt['sampling_rate_hz'] == 20000
    assert receipt['uv_per_count'] == 0.30517578125
    assert receipt['offset'] == 0
    assert receipt['stripped_channels'] == PAIR
    assert receipt['shank_layout_status'] == layout
    assert receipt['extracellular_groups'] == groups
    assert receipt['input_sha256'] == sha256(raw).hexdigest()
    assert receipt['xml_sha256'] == sha256(xml.read_bytes()).hexdigest()
    assert receipt['output_sha256'] == sha256(expected).hexdigest()
    raw[:, 12:] = [-32768, 32767]
    raw.tofile(dat)
    other = out.with_name('changed_pair')
    changed = hc1.extract(dat, xml, other)
    assert changed['input_sha256'] != receipt['input_sha256']
    assert (other / 'voltage.bin').read_bytes() == expected


def test_calibration_does_not_requantize(approved):
    dat, xml, out = approved
    _xml(xml, [*SHANKS, PAIR], voltageRange=5, amplification=500, offset=7)
    receipt = hc1.extract(dat, xml, out)
    assert receipt['uv_per_count'] == 0.152587890625
    assert receipt['offset'] == 7
    assert (out / 'voltage.bin').read_bytes() == np.arange(28, dtype='<i2').reshape(2, 14)[:, :12].tobytes()


@pytest.mark.parametrize('size', [0, 1, 27, 29, 54, 55])
def test_partial_or_empty_frame(approved, size):
    dat, xml, out = approved
    dat.write_bytes(dat.read_bytes()[:size])
    with pytest.raises(ValueError, match='28-byte'):
        hc1.extract(dat, xml, out)
    assert not out.exists()


@pytest.mark.parametrize('groups', [
    [list(range(11)) + [12], [11, 13]], [list(range(14))], SHANKS,
    [*SHANKS, [12], [13]], [*SHANKS, PAIR, PAIR], [*SHANKS, [12, 12]],
    [list(range(11)) + [0], PAIR], [list(range(5)), list(range(5, 12)), PAIR],
    [list(range(11)) + [14], PAIR],
])
def test_not_a_12_plus_2_partition(approved, groups):
    dat, xml, out = approved
    _xml(xml, groups)
    with pytest.raises(ValueError, match='separate group'):
        hc1.extract(dat, xml, out)
    assert not out.exists()


@pytest.mark.parametrize('fields', [
    dict(nBits=8), dict(nChannels=12), dict(samplingRate=30000), dict(voltageRange=0),
    dict(amplification=-1), dict(amplification='inf'), dict(offset='NaN'), dict(offset=None),
])
def test_invalid_acquisition(approved, fields):
    dat, xml, out = approved
    _xml(xml, [*SHANKS, PAIR], **fields)
    with pytest.raises(ValueError):
        hc1.extract(dat, xml, out)
    assert not out.exists()


def test_checkout_freeze_precedes_input_access(segment, monkeypatch):
    dat, xml, out = segment
    state = json.loads(hc1.STATE.read_text())
    assert state['ship'] is False and state['pre_seal_v6']['status'] == 'FROZEN'
    monkeypatch.setattr(hc1, '_checked_path', lambda _: pytest.fail('examined a staging path'))
    with pytest.raises(PermissionError, match='FROZEN'):
        hc1.extract(dat, xml, out)
    result = subprocess.run([sys.executable, '-B', hc1.__file__, dat, xml, out], capture_output=True)
    assert result.returncode != 0 and b'FROZEN' in result.stderr
    assert not out.exists()


def test_ambiguous_freeze_cannot_be_overridden(approved, tmp_path):
    dat, xml, out = approved
    (tmp_path / 'state.json').write_text('{"pre_seal_v6":{"status":"FROZEN","status":"UNFROZEN"}}')
    with pytest.raises(ValueError, match='duplicate'):
        hc1.extract(dat, xml, out)
    assert not out.exists()


def test_refreeze_discards_unreceipted_output(approved, tmp_path, monkeypatch):
    dat, xml, out = approved
    check = hc1._require_approval

    def refreeze():
        check()
        (tmp_path / 'state.json').write_text('{"pre_seal_v6": {"status": "FROZEN"}, "ship": false}')

    monkeypatch.setattr(hc1, '_require_approval', refreeze)
    with pytest.raises(PermissionError, match='FROZEN'):
        hc1.extract(dat, xml, out)
    assert not out.exists()


@pytest.mark.parametrize('bad', ['x.res.1', 'x.CLU', 'x.spk2', 'x.fet.4', 'units'],
                         ids=['res', 'clu', 'spk', 'fet', 'units'])
def test_reject_sidecar_components_before_open(approved, bad):
    dat, xml, out = approved
    for paths in ((dat.with_name(bad + '.dat'), xml, out), (dat, xml.parent / bad / xml.name, out),
                  (dat, xml, out.parent / bad / 'stage')):
        with pytest.raises(ValueError, match='forbidden'):
            hc1.extract(*paths)
    assert not out.exists()


def test_no_overlap_aliases_or_overwrites(approved):
    dat, xml, out = approved
    for target in (dat, xml, dat.parent, dat.parent / 'nested', dat.parent.parent):
        with pytest.raises(ValueError, match='overlaps'):
            hc1.extract(dat, xml, target)
    alias = out.with_name('alias')
    alias.symlink_to(dat.parent, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        hc1.extract(dat, xml, alias / 'nested')
    with pytest.raises(ValueError, match='symlink'):
        hc1.extract(alias / dat.name, xml, out)
    out.mkdir()
    (out / 'voltage.bin').hardlink_to(dat)
    with pytest.raises(ValueError, match='unaliased'):
        hc1.extract(dat, xml, out)
    (out / 'voltage.bin').unlink()
    with pytest.raises(FileExistsError):
        hc1.extract(dat, xml, out)
    assert dat.read_bytes() == np.arange(28, dtype='<i2').tobytes()


def _spike_ticks(shank):
    return np.arange(750 + 250 * shank, FRAMES - 500, 500)


def test_synthetic_cpu_sorters(approved, tmp_path):
    dat, xml, out = approved
    raw = np.random.default_rng(113).normal(0, 12, (FRAMES, 14)).round().astype('<i2')
    t = np.arange(-12, 20)
    wave = -320 * np.exp(-(t / 2.2)**2) + 105 * np.exp(-((t - 5) / 3.5)**2)
    for shank, channels in enumerate(SHANKS):
        pulse = np.rint(wave[:, None] * [0.1, 0.4, 1., 0.55, 0.2, 0.05]).astype('<i2')
        for tick in _spike_ticks(shank):
            raw[np.ix_(tick + t, channels)] += pulse
    raw[::100, 12:] = [-32768, 32767]
    raw.tofile(dat)
    hc1.extract(dat, xml, out)

    # Isolate process-global sorter RNGs, thread settings, imports and caches.
    comp_paths, templates_dir = _resolve_comparator_env()
    paths = [ROOT, ROOT / 'src', ROOT / 'scripts', *comp_paths]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONHASHSEED='0',
               TMPDIR=str(tmp_path), NUMBA_CACHE_DIR=str(tmp_path / 'numba'),
               MPLCONFIGDIR=str(tmp_path / 'mpl'), MPLBACKEND='Agg',
               KILOSORT_LOCAL_DOWNLOADS_PATH=str(templates_dir), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
    subprocess.run([sys.executable, '-B', __file__, out], cwd=ROOT, env=env, check=True)


def _check_ticks(ticks, arm):
    # Recover both interleaved trains on the *original* grid. A missed crop
    # offset, doubled clock or single-shank output must not pass a smoke test.
    assert np.all((ticks >= 0) & (ticks < FRAMES)), arm
    for shank in (0, 1):
        expected = _spike_ticks(shank)
        near = np.any(abs(expected[:, None] - ticks) <= 20, axis=1)
        assert near.mean() > 0.5, (arm, shank, near.sum(), len(ticks))


def _ks4(binary, xy, shanks):
    import torch
    from kilosort import DEFAULT_SETTINGS, io, run_kilosort, spikedetect
    from kilosort.run_kilosort import initialize_ops

    assert version('kilosort') == '4.1.7'
    templates = Path(os.environ['KILOSORT_LOCAL_DOWNLOADS_PATH']) / 'wTEMP.npz'
    assert sha256(templates.read_bytes()).hexdigest() == WTEMP_SHA256
    probe = dict(chanMap=np.arange(12, dtype=np.int32), xc=xy[:, 0], yc=xy[:, 1],
                 kcoords=shanks, n_chan=12)
    settings = dict(n_chan_bin=12, fs=20000, nblocks=0, templates_from_data=False)
    cpu = torch.device('cpu')
    for width in (10, 6):
        # Leave both defaults untouched on the first full sort.
        options = settings if width == 10 else dict(settings, nearest_chans=6, nearest_templates=100)
        results = binary.parent.parent / f'ks4-{width}'
        ops = run_kilosort(options, probe=probe, filename=binary, results_dir=results,
                           data_dtype='int16', device=cpu, torch_thread_lim=1)[0]
        _check_ticks(np.load(results / 'spike_times.npy').ravel(), f'ks4-{width}')
        assert ops['settings']['nearest_templates'] == 100
        assert ops['iC2'].shape == (22, 22)
        assert np.all(np.sort(ops['iC2'].numpy(), axis=0) == np.arange(22)[:, None])
        np.testing.assert_array_equal(ops['xup'], [0, 250])
        np.testing.assert_array_equal(ops['yup'], np.arange(11) * 12.5)
        for index, x in (('iC', ops['xcup']), ('iCC', xy[:, 0])):
            neighbors = ops[index].numpy()
            assert neighbors.shape == (width, len(x))
            assert np.all((xy[neighbors, 0] != x).sum(axis=0) == width - 6)

    for width in range(1, 7):
        indices, _ = spikedetect.nearest_chans(ops['ycup'], xy[:, 1], ops['xcup'], xy[:, 0], width, cpu)
        assert np.all(xy[indices.numpy(), 0] == ops['xcup'])
    for shank in (0, 1):
        selected = io.select_shank(probe, shank)
        np.testing.assert_array_equal(selected['chanMap'], np.flatnonzero(shanks == shank))
        with pytest.warns(UserWarning, match='nearest_chans'):
            _, effective = initialize_ops(DEFAULT_SETTINGS | settings, selected, 'int16', True, False, cpu, False)
        assert effective['nearest_chans'] == 6 and effective['nearest_templates'] == 100


def _smoke(out):
    import torch
    import spikeinterface as si
    import spikeinterface.sorters as sorters
    from benchmark_cpu import LUPIN, OPTIONS, _lupin_rng
    from gensort.contracts import Block, Clock
    from gensort.inference.wideband import production, spike_band

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    binary = out / 'voltage.bin'
    receipt = json.loads((out / 'staging_receipt.json').read_text())
    raw = np.memmap(binary, mode='r', dtype='<i2', shape=(receipt['frame_count'], 12))
    # Fixture wiring only: the listed contacts run from base to tip here.
    xy = np.empty((12, 2), dtype=np.float32)
    shanks = np.empty(12, dtype=np.int32)
    for i, contacts in enumerate(receipt['extracellular_groups']):
        shanks[contacts] = i
        xy[contacts, 0] = 250 * i
        xy[contacts, 1] = 25 * np.arange(6)
    clock = Clock('synthetic', 'adc', len(raw), 0., receipt['sampling_rate_hz'])
    block = spike_band(Block(clock, 0, tuple(map(str, range(12))), tuple(map(str, shanks)),
                             raw, np.ones_like(raw, dtype=bool), (receipt['uv_per_count'],) * 12, (0.,) * 12))
    assert (block.clock.rate_hz, block.start, block.stop) == (20000, 200, FRAMES - 200)
    block.raw.flags.writeable = False
    fit = production(block)
    assert len(fit.discoveries) == 2
    for discovery, contacts in zip(fit.discoveries, SHANKS, strict=True):
        assert {int(c['channel_id']) for c in discovery.candidates} <= set(contacts)
    _check_ticks(np.array([e.sample_index + e.fractional_offset for e in fit.refinement.events]), 'Janus')
    _ks4(binary, xy, shanks)

    assert version('spikeinterface') == '0.106.0' and version('mountainsort5') == '0.5.10'
    recording = si.NumpyRecording(block.raw, block.clock.rate_hz)
    recording.set_dummy_probe_from_locations(xy)
    saved = recording.save(folder=out.parent / 'spike-band', progress_bar=False, n_jobs=1)
    np.testing.assert_array_equal(saved.get_channel_locations(), xy)
    for arm, params in (('mountainsort5', OPTIONS), ('lupin', LUPIN)):
        np.random.seed(113)
        torch.manual_seed(113)
        with _lupin_rng(113) if arm == 'lupin' else nullcontext():
            sorting = sorters.run_sorter(arm, saved, folder=out.parent / arm, verbose=False, **params)
        assert sorting.get_sampling_frequency() == 20000
        _check_ticks(sorting.to_spike_vector()['sample_index'] + block.start, arm)
    assert sha256(raw).hexdigest() == receipt['output_sha256']


if __name__ == '__main__':
    _smoke(Path(sys.argv[1]))
