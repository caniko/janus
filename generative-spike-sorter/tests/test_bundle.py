from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from gensort.bundle import (CurationImportError, export_bundle, import_curation,
                            reconstruct_voltage, validate_bundle)
from gensort.bundle_cli import main
from gensort.inference.local_refit import refit_window
from gensort.inference.wideband import residual
from scripts.generate_sorrel_fixture import POSITIONS_UM, generate_fixture, make_fixture


FACTORY = 'scripts.generate_sorrel_fixture:make_fixture'
LARGE_ID = 2**53 + 1
COLUMNS = dict(event_id='<i8', segment_id='<u4', sample_index='<i8', fractional_offset='<f4',
               amplitude_rel='<f4', unit_idx='<i4', template_version_idx='<i4', component_id='<i8', flags='<u2')


def read_json(path):
    return json.loads(path.read_bytes())


def write_rows(path, *rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def command(seq, kind, *, category='topological', **payload):
    return {'seq': seq, 'timestamp_utc': '2026-12-15T06:00:01Z', 'author': 'curator',
            'class': category, 'kind': kind, 'payload': payload}


def patch_checksum(payload):
    body = {key: payload[key] for key in ('segment_id', 't_start', 't_stop', 'replaced_event_ids',
                                          'new_events', 'alternatives', 'residual_l2_before', 'residual_l2_after')}
    return sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def recorded_patch(root, seq):
    # Refit just the right member of the pair, allocating an ID not representable in binary64.
    window = dict(segment_id=1, t_start=251, t_stop=252)
    patch = refit_window(root, **window, min_next_event_id=LARGE_ID-1)
    return command(seq, 'ApplyRefitPatch', category='physical', **window, **vars(patch))


def event_digest(root):
    digest = sha256()
    for path in sorted((root / 'events').glob('*.npy')):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def components(root):
    return [json.loads(line) for line in (root / 'components.jsonl').read_bytes().splitlines()]


def rewrite_components(root, rows):
    # Keep offsets and digests valid so only the forged evidence is at issue.
    path = root / 'components.jsonl'
    write_rows(path, *rows)
    index = []
    with path.open('rb') as stream:
        for line in stream:
            index.append((stream.tell()-len(line), len(line)))
    np.save(root / 'components.idx.npy', np.asarray(index, dtype='<i8'), allow_pickle=False)
    digest = sha256()
    for name in ('segments.json', 'template_versions.json', 'event_ids.json', 'components.jsonl', 'components.idx.npy'):
        digest.update((root / name).read_bytes())
    manifest = read_json(root / 'manifest.json')
    manifest['invariants']['sidecars_sha256'] = digest.hexdigest()
    (root / 'manifest.json').write_text(json.dumps(manifest))


def wire_ids(root):
    return {(r['segment_id'], r['source_event_id']): r['event_id'] for r in read_json(root / 'event_ids.json')}


def snapshot(root):
    return {p.relative_to(root): sha256(p.read_bytes()).digest() for p in root.rglob('*') if p.is_file()}


def with_ties(fit, block):
    # Native IDs are strings, including two distinct names that collide if parsed as doubles.
    # Place later spikes first, then three at the same tick in reverse unit and offset order.
    def spike(name, version, tick, offset, amp):
        unit = fit.units[version]
        return replace(fit.refinement.events[0], event_id=name, unit_id=unit.unit_id,
                       template_version=unit.template_version, sample_index=tick, fractional_offset=offset,
                       amplitude_rel=amp, time_seconds=block.clock.seconds(tick, offset))

    extra = (spike('isolated', 0, 320, -.182741829, 1.216247832),
             spike(str(LARGE_ID), 2, 160, .371829481, 1.217198472),
             spike('same-unit', 1, 160, .125791324, .916789321),
             spike(str(LARGE_ID - 1), 0, 160, -.348271827, .743918741))
    return replace(fit, seeds=fit.seeds + extra,
                   refinement=replace(fit.refinement, events=extra + fit.refinement.events))


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            if key in os.environ:
                cls.addClassCleanup(os.environ.__setitem__, key, os.environ[key])
            else:
                cls.addClassCleanup(os.environ.pop, key, None)
        cls.fits, cls.blocks = make_fixture()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'bundle'
        self.journal = self.root / 'curation_journal.jsonl'

    def array(self, name, dtype, shape):
        a = np.load(self.root / name, allow_pickle=False)
        self.assertEqual(a.dtype.str, dtype)
        self.assertEqual(a.shape, shape)
        self.assertTrue(a.flags.c_contiguous)
        return a

    def check_schema(self, fits, blocks):
        manifest = validate_bundle(self.root)
        self.assertEqual(manifest, read_json(self.root / 'manifest.json'))
        self.assertEqual(manifest['schema'], 'janus-bundle/v1')
        self.assertEqual(manifest['producer']['name'], 'janus')
        self.assertEqual(manifest['sampling_rate_hz'], blocks[0].clock.rate_hz)
        self.assertEqual(manifest['channel_ids'], list(blocks[0].channel_ids))
        self.assertEqual(manifest['channel_groups'], list(blocks[0].group_ids))
        self.assertEqual(manifest['n_channels'], len(blocks[0].channel_ids))
        self.assertEqual(manifest['views']['spike_band'], dict(available=True, dtype='float32', scale_uv=1.))
        self.assertTrue(manifest['views']['cmr']['derived_on_gpu'])
        for capability in ('multi_segment', 'sub_sample_times', 'multi_version_templates'):
            self.assertTrue(manifest['capabilities'][capability])
        inv = manifest['invariants']
        self.assertEqual(inv['events_sha256'], event_digest(self.root))
        self.assertEqual(inv['templates_sha256'], sha256((self.root / 'templates.npy').read_bytes()).hexdigest())
        segments = read_json(self.root / 'segments.json')
        start = 0
        for sid, (s, block) in enumerate(zip(segments, blocks, strict=True)):
            self.assertEqual((s['segment_id'], s['n_samples'], s['start_sample']), (sid, len(block.raw), start))
            self.assertEqual((s['source_segment_id'], s['source_start_sample']), (block.clock.segment_id, block.start))
            raw = (self.root / s['path']).read_bytes()
            self.assertEqual(raw, block.voltage().astype('<f4').tobytes())
            self.assertEqual(inv['voltage_sha256'][sid], sha256(raw).hexdigest())
            start += len(block.raw)

        fit = fits[0]
        versions = read_json(self.root / 'template_versions.json')
        k, d = fit.coefficients[0].shape
        self.assertEqual(manifest['template_window'], dict(pre_samples=k//2, post_samples=k-k//2, n_samples=k))
        bank = self.array('templates.npy', '<f4', (len(fit.units), k, d))
        for j, (v, unit, coeff) in enumerate(zip(versions, fit.units, fit.coefficients, strict=True)):
            self.assertEqual((v['template_version_idx'], v['unit_idx']), (j, (0, 0, 1)[j]))
            self.assertEqual((v['unit_id'], v['template_version']), unit.key)
            self.assertEqual(v['baseline_amplitude_uv'], unit.baseline_amplitude_uv)
            np.testing.assert_array_equal(bank[j], (coeff * unit.baseline_amplitude_uv).astype('<f4'))
        return manifest

    def check_events(self, fits, blocks, isolated_flags):
        ids = wire_ids(self.root)
        self.assertEqual(set(ids), {(sid, e.event_id) for sid, fit in enumerate(fits) for e in fit.seeds})
        self.assertEqual(len(set(ids.values())), len(ids))
        self.assertTrue(all(type(i) is int for i in ids.values()))
        expected = []
        cid = 0
        for sid, (fit, block) in enumerate(zip(fits, blocks, strict=True)):
            owners = {}
            for row in fit.refinement.trace:
                # Every selected fixture component is a cross-group coincidence.
                flags = 4 | {'ambiguous': 1, 'truncated': 2}.get(row['status'], 0)
                for name in row['selected']:
                    owners[name] = cid, flags
                cid += 1
            versions = {unit.key: j for j, unit in enumerate(fit.units)}
            for e in fit.refinement.events:
                version = versions[e.key]
                component, flags = owners.get(e.event_id, (-1, isolated_flags.get(e.event_id, 0)))
                expected.append(dict(event_id=ids[sid, e.event_id], segment_id=sid,
                                     sample_index=e.sample_index-block.start, fractional_offset=e.fractional_offset,
                                     amplitude_rel=e.amplitude_rel, unit_idx=(0, 0, 1)[version],
                                     template_version_idx=version, component_id=component, flags=flags))
        expected.sort(key=lambda r: (r['segment_id'], r['sample_index'], r['event_id']))
        self.assertEqual({p.name for p in (self.root / 'events').iterdir()}, {name+'.npy' for name in COLUMNS})
        for name, dtype in COLUMNS.items():
            column = self.array(f'events/{name}.npy', dtype, (len(expected),))
            np.testing.assert_array_equal(column, np.array([r[name] for r in expected], dtype=dtype), err_msg=name)
        return ids

    def test_single_segment_nonzero_source_start(self):
        fit, block = self.fits[0], self.blocks[0]
        block = replace(block, start=16, raw=block.raw[16:], valid=block.valid[16:])
        export_bundle(fit, block, self.root)
        manifest = self.check_schema((fit,), (block,))
        self.assertFalse(manifest['channel_positions_known'])
        self.check_events((fit,), (block,), {})
        self.check_voltage(0, fit, block, manifest)
        self.assertEqual(import_curation(fit, self.root).fit.refinement.events, fit.refinement.events)

    def test_multi_segment_schema_and_voltage(self):
        export_bundle(self.fits, self.blocks, self.root, metadata={'channel_positions_um': POSITIONS_UM})
        manifest = self.check_schema(self.fits, self.blocks)
        self.assertEqual(manifest['channel_positions_um'], POSITIONS_UM)
        self.check_events(self.fits, self.blocks, {})
        for sid, (fit, block) in enumerate(zip(self.fits, self.blocks, strict=True)):
            self.check_voltage(sid, fit, block, manifest)

    def check_l2(self, actual, reference):
        norm = np.linalg.norm(reference)
        if norm == 0:
            np.testing.assert_array_equal(actual, reference)
        else:
            self.assertLess(np.linalg.norm(actual - reference) / norm, 1e-4)

    def check_voltage(self, sid, fit, block, manifest):
        r = residual(block, fit)
        y = block.voltage()
        self.assertEqual(manifest['invariants']['residual_l2_by_segment'][sid], np.linalg.norm(r))
        whole = reconstruct_voltage(self.root, sid, 0, len(y))
        prediction = y - r
        self.check_l2(whole[0], prediction)
        self.check_l2(whole[1], r)
        np.testing.assert_array_equal(whole[1], y.astype('<f4') - whole[0])
        center = fit.refinement.events[0].sample_index - block.start
        for start, stop in ((0, center), (center, center+7), (center+1, len(y)), (len(y), len(y))):
            predicted, error = reconstruct_voltage(self.root, sid, start, stop)
            np.testing.assert_array_equal(predicted, whole[0][start:stop])
            np.testing.assert_array_equal(error, whole[1][start:stop])
            self.check_l2(predicted, prediction[start:stop])
            self.check_l2(error, r[start:stop])

    def test_both_outer_spline_tails_and_zero_reference(self):
        fit, block = self.fits[0], self.blocks[0]
        # Nonzero end knots expose omissions of just the outermost +/-2 samples.
        spikes = tuple(replace(fit.seeds[0], event_id=str(t), sample_index=t,
                               fractional_offset=x, time_seconds=block.clock.seconds(t, x))
                       for t, x in ((64, -.375), (128, .375)))
        fit = replace(fit, units=fit.units[:1], coefficients=(np.ones((5, 4)),), seeds=spikes,
                      refinement=replace(fit.refinement, events=spikes, rejected=(), trace=()))
        silent = replace(fit, seeds=(), refinement=replace(fit.refinement, events=()))
        blocks = (replace(block, gain_uv=(2.,)*4, offset_uv=(.5,)*4), replace(block, raw=np.zeros_like(block.raw)))
        export_bundle((fit, silent), blocks, self.root)
        m = validate_bundle(self.root)
        self.check_voltage(0, fit, blocks[0], m)
        r = residual(blocks[0], fit)
        for t in (64-4, 128+4):
            y_hat, error = reconstruct_voltage(self.root, 0, t, t+1)
            expected = blocks[0].voltage()[t:t+1] - r[t:t+1]
            self.assertTrue(expected.any())
            self.check_l2(y_hat, expected)
            self.check_l2(error, r[t:t+1])
        self.assertEqual(m['invariants']['residual_l2_by_segment'][1], 0.)
        for a in reconstruct_voltage(self.root, 1, 0, len(block.raw)):
            self.check_l2(a, np.zeros_like(block.raw))

    def exact_impulse(self, baseline):
        fit, block = self.fits[0], self.blocks[0]
        unit = replace(fit.units[0], baseline_amplitude_uv=baseline)
        coeff = np.zeros((3, len(block.channel_ids)))
        coeff[1, 0] = 1.
        event = replace(fit.seeds[0], fractional_offset=0., amplitude_rel=1.,
                        time_seconds=block.clock.seconds(fit.seeds[0].sample_index))
        fit = replace(fit, units=(unit,), coefficients=(coeff,), seeds=(event,),
                      refinement=replace(fit.refinement, events=(event,), rejected=(), trace=()))
        zero = replace(block, raw=np.zeros_like(block.raw))
        return fit, replace(zero, raw=-residual(zero, fit))

    def test_float32_cancellation_cannot_publish_zero_or_near_zero_residual(self):
        fit, block = self.exact_impulse(1.)
        # The center sample is 2/3: rounding the voltage alone leaves ~2e-8.
        self.assertFalse(residual(block, fit).any())
        with self.assertRaisesRegex(ValueError, 'segment 0.*residual'):
            export_bundle(fit, block, self.root)
        self.assertFalse((self.root / 'manifest.json').exists())

        raw = block.raw.copy()
        raw[fit.seeds[0].sample_index, 0] += 1e-10
        near = replace(block, raw=raw)
        self.assertGreater(np.linalg.norm(residual(near, fit)), 0.)
        root = self.root.parent / 'near'
        # A large residual in a different segment must not dilute this failure.
        with self.assertRaisesRegex(ValueError, 'segment 1.*residual'):
            export_bundle((fit, fit), (self.blocks[0], near), root)
        self.assertFalse((root / 'manifest.json').exists())

    def test_exactly_representable_zero_residual_with_active_event(self):
        fit, block = self.exact_impulse(6.)  # spline samples 1, 4, 1
        export_bundle(fit, block, self.root)
        manifest = validate_bundle(self.root)
        self.assertEqual(manifest['invariants']['residual_l2_by_segment'], [0.])
        self.check_voltage(0, fit, block, manifest)

    def test_indexed_component_evidence(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        traces = [(sid, row) for sid, fit in enumerate(self.fits) for row in fit.refinement.trace]
        index = self.array('components.idx.npy', '<i8', (len(traces), 2))
        data = (self.root / 'components.jsonl').read_bytes()
        cursor = 0
        for cid, (sid, trace) in enumerate(traces):
            start, length = index[cid]
            self.assertEqual(start, cursor)
            raw = data[start:start+length]
            self.assertTrue(raw.endswith(b'\n'))
            row = json.loads(raw)
            self.assertEqual((row['component_id'], row['segment_id']), (cid, sid))
            for key in ('t_start', 't_stop', 'status', 'truncated', 'n_primary_seeds',
                        'ambiguity_margin', 'unexplained_residual_energy'):
                self.assertEqual(row[key], trace[key])
            self.assertEqual(row['score_type'], self.fits[sid].refinement.score_type)
            self.assertEqual(row['seed_ids'], [ids[sid, i] for i in trace['ids']])
            rejected = set(trace['ids']) - set(trace['selected'])
            self.assertEqual({e['seed_id'] for e in row['rejected']}, {ids[sid, i] for i in rejected})
            choice = row['alternatives'][row['selected_alternative_idx']]
            self.assertEqual(choice['seed_ids'], [ids[sid, i] for i in trace['selected']])
            for j, (alt, trial) in enumerate(zip(row['alternatives'], trace['alternatives'], strict=True)):
                self.assertTrue(alt['replayable'])
                self.assertEqual((alt['alt_idx'], alt['score']), (j, trial['score']))
                self.assertEqual(alt['loss_delta'], trial['score'] - trace['after'])
                self.assertEqual(alt['seed_ids'], [ids[sid, i] for i in trial['ids']])
                for fields, e in zip(alt['events'], trial['events'], strict=True):
                    self.assertEqual(fields['event_id'], ids[sid, e.event_id])
                    for key in ('sample_index', 'fractional_offset', 'amplitude_rel', 'time_seconds'):
                        self.assertEqual(fields[key], getattr(e, key))
            cursor += length
        self.assertEqual(cursor, len(data))

    def test_trial_events_must_match_native_seed_ids(self):
        fit = self.fits[0]
        row, *rest = fit.refinement.trace
        trials = list(row['alternatives'])
        j = next(j for j, trial in enumerate(trials) if trial['ids'] == ['take-A:right'])
        for case, events in (('wrong', [fit.seeds[0]]), ('missing', []), ('duplicate', trials[j]['events'] * 2)):
            with self.subTest(case=case):
                trials[j] = dict(trials[j], events=events)
                malformed = replace(fit, refinement=replace(fit.refinement, trace=(dict(row, alternatives=trials), *rest)))
                with self.assertRaisesRegex(ValueError, 'event IDs.*seed IDs'):
                    export_bundle(malformed, self.blocks[0], self.root / case)
                self.assertFalse((self.root / case / 'manifest.json').exists())

    def test_rehashed_trial_cannot_activate_a_different_seed(self):
        fit = self.fits[0]
        export_bundle(fit, self.blocks[0], self.root)
        ids = wire_ids(self.root)
        rows = components(self.root)
        trials = rows[0]['alternatives']
        right = next(t for t in trials if t['seed_ids'] == [ids[0, 'take-A:right']])
        left = next(t for t in trials if t['seed_ids'] == [ids[0, 'take-A:left']])
        for case, events in (('wrong', left['events']), ('missing', []), ('duplicate', right['events'] * 2)):
            with self.subTest(case=case):
                right['events'] = events
                rewrite_components(self.root, rows)
                with self.assertRaisesRegex(ValueError, 'event ID'):
                    validate_bundle(self.root)
                write_rows(self.journal, command(1, 'SelectAlternative', component_id=0, alt_idx=right['alt_idx']))
                with self.assertRaises(CurationImportError) as error:
                    import_curation(fit, self.root)
                self.assertEqual(error.exception.code, 'invalid_bundle')

    def test_tied_rows_merge_then_split_at_native_precision(self):
        fits = tuple(map(with_ties, self.fits, self.blocks))
        flags = {str(LARGE_ID): 8, 'same-unit': 16}
        export_bundle(fits, self.blocks, self.root, metadata={'event_flags': flags})
        ids = self.check_events(fits, self.blocks, {str(LARGE_ID): 12, 'same-unit': 20, str(LARGE_ID-1): 4})
        for sid in range(2):
            self.assertLess(ids[sid, str(LARGE_ID)], ids[sid, 'same-unit'])
            self.assertLess(ids[sid, 'same-unit'], ids[sid, str(LARGE_ID-1)])
        moved = [ids[0, str(LARGE_ID)], ids[0, 'same-unit'], ids[1, str(LARGE_ID-1)]]
        write_rows(self.journal, command(1, 'LabelUnit', unit_idx=0, label='good'),
                   command(2, 'MergeUnits', source_unit_idxs=[1], target_unit_idx=0),
                   command(3, 'SplitUnit', source_unit_idx=0, event_ids=moved, new_unit_idx=7))
        before = snapshot(self.root)
        result = import_curation(fits, self.root)
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(result.labels, {0: 'good'})
        self.assertEqual(result.event_ids, {i: name for (sid, name), i in ids.items()})
        self.assertEqual(result.segment_ids, {i: sid for (sid, name), i in ids.items()})
        self.assertEqual(result.template_keys, {j: u.key for j, u in enumerate(fits[0].units)})
        active = {ids[sid, e.event_id] for sid, fit in enumerate(fits) for e in fit.refinement.events}
        self.assertEqual(result.unit_assignments, {i: 7 if i in moved else 0 for i in active})
        self.assertEqual(set(result.template_assignments), active)
        for sid, (original, curated, block) in enumerate(zip(fits, result.fit, self.blocks, strict=True)):
            bank = {u.key: (u, c) for u, c in zip(curated.units, curated.coefficients, strict=True)}
            versions = {u.key: j for j, u in enumerate(original.units)}
            for old, new in zip(original.refinement.events, curated.refinement.events, strict=True):
                i = ids[sid, old.event_id]
                j = versions[old.key]
                self.assertEqual(result.template_assignments[i], j)
                uid = result.unit_ids[7 if i in moved else 0]
                self.assertEqual(new, replace(old, unit_id=uid, template_version=new.template_version))
                unit, coeff = bank[new.key]
                self.assertEqual(unit, replace(original.units[j], unit_id=uid, template_version=new.template_version))
                np.testing.assert_array_equal(coeff, original.coefficients[j])
            self.assertEqual(residual(block, original).tobytes(), residual(block, curated).tobytes())

    def test_select_prescored_alternative_only(self):
        fit, block = self.fits[0], self.blocks[0]
        trace = fit.refinement.trace[0]
        self.assertEqual(trace['status'], 'ambiguous')
        j, rival = next((j, a) for j, a in enumerate(trace['alternatives'])
                        if len(a['ids']) == 2 and 'take-A:right' in a['ids'] and a['ids'] != trace['selected'])
        # Distinguish the scored waveform from its unoptimized seed. Keep an
        # active neighbor in the same segment, outside the edited component.
        promoted, = set(rival['ids']) - set(trace['selected'])
        seeds = tuple(replace(e, amplitude_rel=.61) if e.event_id == promoted else e for e in fit.seeds)
        other = replace(seeds[0], event_id='neighbor', sample_index=300, fractional_offset=.25,
                        time_seconds=block.clock.seconds(300, .25))
        fit = replace(fit, seeds=seeds + (other,), refinement=replace(
            fit.refinement, events=fit.refinement.events + (other,),
            rejected=tuple(e for e in seeds if e.event_id not in trace['selected'])))
        fits = (fit, self.fits[1])
        export_bundle(fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        write_rows(self.journal, command(1, 'SelectAlternative', component_id=0, alt_idx=j))
        result = import_curation(fits, self.root)
        changed, neighbor = result.fit
        selected = (*rival['events'], other)
        self.assertCountEqual(changed.refinement.events, selected)
        self.assertNotIn(promoted, {e.event_id for e in changed.refinement.rejected})
        self.assertEqual(neighbor.refinement.events, self.fits[1].refinement.events)
        versions = {u.key: j for j, u in enumerate(fit.units)}
        expected = {ids[sid, e.event_id]: versions[e.key] for sid, events in
                    enumerate((selected, self.fits[1].refinement.events)) for e in events}
        self.assertEqual(result.template_assignments, expected)
        self.assertEqual(result.unit_assignments, {i: (0, 0, 1)[v] for i, v in expected.items()})
        before, after = residual(block, fit), residual(block, changed)
        left, right = trace['t_start'], trace['t_stop']
        self.assertFalse(np.array_equal(before[left:right], after[left:right]))
        np.testing.assert_array_equal(before[:left], after[:left])
        np.testing.assert_array_equal(before[right:], after[right:])
        np.testing.assert_array_equal(residual(self.blocks[1], neighbor), residual(self.blocks[1], self.fits[1]))

    def test_promotion_preserves_unrelated_native_ties_and_residual_bytes(self):
        block = self.blocks[0]
        fit = with_ties(self.fits[0], block)
        trace = fit.refinement.trace[0]
        export_bundle(fit, block, self.root)
        ids = self.check_events((fit,), (block,), {str(LARGE_ID): 4, 'same-unit': 4, str(LARGE_ID-1): 4})
        write_rows(self.journal, command(1, 'SelectAlternative', component_id=0, alt_idx=1))
        result = import_curation(fit, self.root)
        for name in (str(LARGE_ID), str(LARGE_ID-1)):
            self.assertEqual(result.event_ids[ids[0, name]], name)
        events = result.fit.refinement.events
        self.assertEqual([e for e in events if e.event_id not in trace['ids']],
                         [e for e in fit.refinement.events if e.event_id not in trace['ids']])
        self.assertCountEqual([e for e in events if e.event_id in trace['ids']], trace['alternatives'][1]['events'])
        before, after = residual(block, fit), residual(block, result.fit)
        left, right = trace['t_start'], trace['t_stop']
        self.assertNotEqual(before[left:right].tobytes(), after[left:right].tobytes())
        self.assertEqual(before[:left].tobytes(), after[:left].tobytes())
        self.assertEqual(before[right:].tobytes(), after[right:].tobytes())

    def test_incomplete_support_selection_is_not_a_replayable_trial(self):
        fit = self.fits[0]
        row, *rest = fit.refinement.trace
        incomplete = dict(ids=row['ids'], status='incomplete_support')
        fit = replace(fit, refinement=replace(fit.refinement, trace=(incomplete, *rest)))
        export_bundle(fit, self.blocks[0], self.root)
        validate_bundle(self.root)
        self.assertEqual(import_curation(fit, self.root).fit.refinement.events, fit.refinement.events)
        rows = components(self.root)
        selected, = rows[0]['alternatives']
        ids = wire_ids(self.root)
        keep, drop = (ids[0, name] for name in row['selected'])
        self.assertEqual({e['event_id'] for e in selected['events']}, {keep, drop})
        self.assertFalse(selected['replayable'])
        resolve = command(1, 'ResolveDuplicate', component_id=0, mode='single_unit',
                          keep_event_ids=[keep], drop_event_ids=[drop])
        write_rows(self.journal, resolve)
        self.assertNotIn(drop, import_curation(fit, self.root).unit_assignments)
        write_rows(self.journal, resolve, command(2, 'SelectAlternative', component_id=0, alt_idx=0))
        # Older bundles advertised native_selection as replayable, sometimes
        # with an 'after' value that was not a score for this selection.
        for flag, score in ((False, None), (True, None), (True, 0.)):
            with self.subTest(replayable=flag, score=score):
                if flag:
                    selected.update(replayable=True, score=score)
                    rewrite_components(self.root, rows)
                with self.assertRaises(CurationImportError) as error:
                    import_curation(fit, self.root)
                exc = error.exception
                self.assertEqual((exc.code, exc.line, exc.seq), ('invalid_command', 2, 2))

    def test_scored_null_and_winner_but_not_unscored_exact_events(self):
        fit = self.fits[0]
        row, *rest = fit.refinement.trace
        trials = [dict(ids=t['ids'], score=t['score']) for t in row['alternatives']]
        null = next(j for j, trial in enumerate(trials) if not trial['ids'])
        winner = next(j for j, trial in enumerate(trials) if trial['ids'] == row['selected'])
        trials[1] = dict(row['alternatives'][1], score=None)
        fit = replace(fit, refinement=replace(fit.refinement, trace=(dict(row, alternatives=trials), *rest)))
        export_bundle(fit, self.blocks[0], self.root)
        clear = command(1, 'SelectAlternative', component_id=0, alt_idx=null)
        write_rows(self.journal, clear)
        self.assertFalse(import_curation(fit, self.root).fit.refinement.events)
        write_rows(self.journal, clear, command(2, 'SelectAlternative', component_id=0, alt_idx=winner))
        self.assertEqual(import_curation(fit, self.root).fit.refinement.events, fit.refinement.events)
        rows = components(self.root)
        rival = rows[0]['alternatives'][1]
        self.assertFalse(rival['replayable'])
        rival['replayable'] = True
        rewrite_components(self.root, rows)
        write_rows(self.journal, command(1, 'SelectAlternative', component_id=0, alt_idx=1))
        with self.assertRaises(CurationImportError) as error:
            import_curation(fit, self.root)
        self.assertEqual(error.exception.code, 'invalid_command')

    def test_score_alone_cannot_replay_an_unoptimized_seed(self):
        fit = self.fits[0]
        row, *rest = fit.refinement.trace
        trials = [{k: v for k, v in trial.items() if k != 'events'} for trial in row['alternatives']]
        losing = next(j for j, a in enumerate(trials) if a['ids'] and a['ids'] != row['selected'])
        fit = replace(fit, refinement=replace(fit.refinement, trace=(dict(row, alternatives=trials), *rest)))
        export_bundle(fit, self.blocks[0], self.root)
        write_rows(self.journal, command(1, 'SelectAlternative', component_id=0, alt_idx=losing))
        with self.assertRaises(CurationImportError) as error:
            import_curation(fit, self.root)
        self.assertEqual(error.exception.code, 'invalid_command')

    def test_resolve_duplicate(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        left, right = (ids[1, 'take-B:pair-'+k] for k in ('left', 'right'))
        for mode, keep, drop in (('single_unit', [right], [left]), ('superposition', [left, right], [])):
            with self.subTest(mode=mode):
                write_rows(self.journal, command(1, 'ResolveDuplicate', component_id=3, mode=mode,
                                                 keep_event_ids=keep, drop_event_ids=drop))
                result = import_curation(self.fits, self.root)
                self.assertEqual(result.fit[0].refinement.events, self.fits[0].refinement.events)
                expected = tuple(e for e in self.fits[1].refinement.events if ids[1, e.event_id] not in drop)
                self.assertEqual(result.fit[1].refinement.events, expected)
                self.assertEqual(set(result.unit_assignments) & {left, right}, set(keep))
                self.assertEqual(set(result.template_assignments) & {left, right}, set(keep))

    def test_notes_preserve_metadata_and_deduplicate_only_mirrored_seq(self):
        export_bundle(self.fits, self.blocks, self.root)
        target = wire_ids(self.root)[0, 'take-A:right']
        payload = dict(target_kind='event', target_id=target, text='  μV\n"same"\t終  ')
        first = command(LARGE_ID, 'SetNote', **payload)
        second = command(2**64-1, 'SetNote', **payload)
        write_rows(self.journal, first, second)
        mirror = dict(payload, seq=first['seq'], author='curator', timestamp_utc=first['timestamp_utc'],
                      metadata={'tags': ['α', 'β'], 'revision': 9})
        unit = dict(target_kind='unit', target_id=0, text='unit', author='other')
        component = dict(target_kind='component', target_id=1, text='component', color='blue')
        notes = self.root / 'notes.jsonl'
        write_rows(notes, mirror, unit, component)
        result = import_curation(self.fits, self.root)
        unmirrored = {k: v for k, v in second.items() if k != 'payload'}
        self.assertCountEqual(result.notes, [mirror, unit, component, {**unmirrored, **payload}])
        self.assertTrue(all(type(row['target_id']) is int for row in result.notes))
        write_rows(notes, dict(mirror, text='different'))
        with self.assertRaises(CurationImportError) as error:
            import_curation(self.fits, self.root)
        self.assertEqual(error.exception.code, 'invalid_note')

    def test_repeated_note_mirrors_are_lossless_or_report_the_conflicting_line(self):
        export_bundle(self.fits, self.blocks, self.root)
        payload = dict(target_kind='component', target_id=0, text='  μV\n"same"\t終  ')
        write_rows(self.journal, command(LARGE_ID, 'SetNote', **payload),
                   command(LARGE_ID+1, 'SetNote', **payload))
        mirror = dict(payload, seq=LARGE_ID, metadata={'revision': LARGE_ID, 'tags': ['α', 'β'], 'pinned': True})
        other = dict(mirror, seq=LARGE_ID+1)
        notes = self.root / 'notes.jsonl'
        write_rows(notes, mirror, payload, mirror, other, payload)
        result = import_curation(self.fits, self.root)
        self.assertEqual(result.notes, [mirror, payload, other, payload])
        for conflict in (dict(mirror, text='changed'), dict(mirror, metadata=dict(mirror['metadata'], pinned=1))):
            with self.subTest(conflict=conflict):
                write_rows(notes, mirror, other, mirror, conflict)
                with self.assertRaises(CurationImportError) as error:
                    import_curation(self.fits, self.root)
                exc = error.exception
                self.assertEqual((exc.code, exc.line, exc.seq), ('invalid_note', 4, LARGE_ID))

    def test_reject_corruption(self):
        export_bundle(self.fits, self.blocks, self.root)
        for name, reason in [('events/amplitude_rel.npy', 'events_sha256'), ('templates.npy', 'templates_sha256'),
                             ('components.jsonl', 'sidecar'), ('segments/seg_0000.f32', 'voltage')]:
            with self.subTest(name=name):
                path = self.root / name
                data = path.read_bytes()
                path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, reason):
                    validate_bundle(self.root)
                with self.assertRaises(CurationImportError) as error:
                    import_curation(self.fits, self.root)
                self.assertEqual(error.exception.code, 'invalid_bundle')
                path.write_bytes(data)

    def test_reject_malformed_columns_even_with_matching_digest(self):
        export_bundle(self.fits, self.blocks, self.root)
        manifest = self.root / 'manifest.json'
        m = read_json(manifest)
        for name, bad in [('event_id', 'duplicate'), ('event_id', 'missing'), ('sample_index', 'order'),
                          ('unit_idx', 'dtype'), ('template_version_idx', 'version')]:
            with self.subTest(bad=bad):
                path = self.root / 'events' / (name+'.npy')
                original = path.read_bytes()
                a = np.load(path, allow_pickle=False)
                if bad == 'duplicate':
                    a[1] = a[0]
                elif bad == 'missing':
                    a[1] = LARGE_ID
                elif bad == 'order':
                    a[1] = a[0]-1
                elif bad == 'dtype':
                    a = a.astype('<i8')
                else:
                    a[0] = len(self.fits[0].units)
                np.save(path, a, allow_pickle=False)
                m['invariants']['events_sha256'] = event_digest(self.root)
                manifest.write_text(json.dumps(m))
                with self.assertRaises(ValueError):
                    validate_bundle(self.root)
                with self.assertRaises(CurationImportError) as error:
                    import_curation(self.fits, self.root)
                self.assertEqual(error.exception.code, 'invalid_bundle')
                path.write_bytes(original)

    def test_reject_stale_native_precision_and_missing_active_event(self):
        block = self.blocks[0]
        fit = with_ties(self.fits[0], block)
        export_bundle(fit, block, self.root)
        event, *rest = fit.refinement.events
        altered = replace(event, amplitude_rel=event.amplitude_rel + 1e-12)
        self.assertEqual(np.float32(altered.amplitude_rel), np.float32(event.amplitude_rel))
        stale = replace(fit, refinement=replace(fit.refinement, events=(altered, *rest)))
        with self.assertRaises(CurationImportError) as error:
            import_curation(stale, self.root)
        self.assertEqual(error.exception.code, 'invalid_bundle')

        # Remove the final isolated spike consistently from all nine columns.
        for path in (self.root / 'events').glob('*.npy'):
            np.save(path, np.load(path, allow_pickle=False)[:-1], allow_pickle=False)
        manifest = self.root / 'manifest.json'
        m = read_json(manifest)
        m['invariants']['events_sha256'] = event_digest(self.root)
        manifest.write_text(json.dumps(m))
        with self.assertRaises(CurationImportError) as error:
            import_curation(fit, self.root)
        self.assertEqual(error.exception.code, 'invalid_bundle')

    def test_reject_invalid_commands(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        event = ids[0, 'take-A:right']
        label = command(3, 'LabelUnit', unit_idx=0, label='good')
        count = len(self.fits[0].refinement.trace[0]['alternatives'])
        invalid = [command(4, 'SelectAlternative', component_id=0, alt_idx=count),
                   command(4, 'SelectAlternative', component_id=0, alt_idx=-1),
                   command(4, 'SelectAlternative', component_id=99, alt_idx=0),
                   command(4, 'ResolveDuplicate', component_id=0, keep_event_ids=[event], drop_event_ids=[],
                           mode='single_unit'),
                   command(4, 'SetNote', target_kind='event', target_id=str(event), text='bad ID'),
                   label, dict(label, seq=2), dict(label, seq=2**64)]
        for group in ([event, event], [LARGE_ID], [ids[0, 'take-A:weak']], [float(event)]):
            invalid.append(command(4, 'SplitUnit', source_unit_idx=1, new_unit_idx=8, event_ids=group))
        for row in invalid:
            with self.subTest(row=row):
                write_rows(self.journal, label, row)
                with self.assertRaises(CurationImportError) as error:
                    import_curation(self.fits, self.root)
                exc = error.exception
                self.assertEqual((exc.code, exc.line, exc.seq, exc.kind), ('invalid_command', 2, row['seq'], row['kind']))

    def test_physical_commands_require_explicit_deferral(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        deleted = ids[0, 'take-A:right']
        requests = [command(1, 'RequestDeleteEvent', category='physical', event_id=deleted, t_start=98, t_stop=99),
                    command(2, 'RequestRescueSpike', category='physical', segment_id=1, sample_index=164,
                            channel_hint=2, target_unit_idx=1),
                    command(3, 'PromoteAbstention', category='physical', component_id=1)]
        write_rows(self.journal, *requests)
        with self.assertRaises(CurationImportError) as error:
            import_curation(self.fits, self.root)
        self.assertEqual((error.exception.code, error.exception.line), ('physical_edit', 1))
        before = snapshot(self.root)
        active = {ids[sid, e.event_id] for sid, fit in enumerate(self.fits) for e in fit.refinement.events}
        for blocks in (self.blocks, None):
            with self.subTest(native=blocks is not None):
                result = import_curation(self.fits, self.root, allow_deferred_physical=True, blocks=blocks)
                self.assertEqual(snapshot(self.root), before)
                self.assertEqual(result.deferred_physical, requests)
                receipts = result.refit_receipts
                last = requests[-1]['seq']
                for row in receipts:
                    self.assertGreater(row['seq'], last)
                    last = row['seq']
                    self.assertEqual((row['class'], row['kind']), ('physical', 'ApplyRefitPatch'))
                    payload = row['payload']
                    self.assertTrue(payload['refit_id'])
                    self.assertEqual(payload['patch_sha256'], patch_checksum(payload))
                deletion, rescue, promotion = (r['payload'] for r in receipts)
                self.assertEqual(deletion['replaced_event_ids'], [deleted])
                self.assertEqual(deletion['new_events'], [])
                self.assertGreater(deletion['residual_l2_after'], deletion['residual_l2_before'])
                # No other spikes on this support: distinguish native voltage from the float32 file.
                margin = len(self.fits[1].coefficients[0])//2 + 2
                sl = slice(rescue['t_start']-margin, rescue['t_stop']+margin)
                voltage = self.blocks[1].voltage()[sl]
                if blocks is None:
                    voltage = voltage.astype('<f4').astype(float)
                self.assertAlmostEqual(rescue['residual_l2_before'], np.linalg.norm(voltage), places=11)
                expected = active - {deleted}
                for p, sid, tick in ((rescue, 1, 164), (promotion, 0, 248)):
                    self.assertEqual(p['segment_id'], sid)
                    self.assertEqual(p['replaced_event_ids'], [])
                    event, = p['new_events']
                    key = event['event_id']
                    self.assertGreater(key, max(ids.values()))
                    self.assertNotIn(key, expected)
                    expected.add(key)
                    self.assertEqual(result.segment_ids[key], sid)
                    self.assertEqual((result.unit_assignments[key], result.template_assignments[key]), (1, 2))
                    self.assertIn([key], [a['seed_ids'] for a in p['alternatives']])
                    self.assertLessEqual(abs(event['sample_index']-tick), 1)
                    native = next(e for e in result.fit[sid].refinement.events if e.event_id == result.event_ids[key])
                    self.assertEqual(native.key, self.fits[sid].units[2].key)
                    for field in ('sample_index', 'fractional_offset', 'amplitude_rel'):
                        self.assertEqual(getattr(native, field), event[field])
                    self.assertEqual(native.time_seconds, self.blocks[sid].clock.seconds(
                        event['sample_index'], event['fractional_offset']))
                self.assertEqual(set(result.unit_assignments), expected)
                self.assertEqual(set(result.template_assignments), expected)
                self.assertNotIn('take-A:right', {e.event_id for e in result.fit[0].refinement.events})

                # A recorded journal needs neither solver opt-in nor the original native voltage.
                paired = []
                for i, (request, receipt) in enumerate(zip(requests, receipts, strict=True)):
                    paired.extend((dict(request, seq=2*i+1), dict(receipt, seq=2*i+2)))
                journal = self.root.parent / 'recorded.jsonl'
                for records in (receipts, paired):
                    write_rows(journal, *records)
                    replay = import_curation(self.fits, self.root, journal_path=journal)
                    self.assertEqual(replay.deferred_physical, [])
                    self.assertEqual(replay.refit_receipts, [])
                    self.assertEqual(replay.unit_assignments, result.unit_assignments)
                    self.assertEqual(replay.template_assignments, result.template_assignments)
                    for actual, solved in zip(replay.fit, result.fit, strict=True):
                        self.assertEqual(actual.refinement.events, solved.refinement.events)
                        self.assertEqual(actual.refinement.rejected, solved.refinement.rejected)

    def test_queued_rescue_sees_previous_deletion_at_nonzero_segment_start(self):
        fit, block = self.fits[1], self.blocks[1]
        block = replace(block, start=16, raw=block.raw[16:], valid=block.valid[16:])
        export_bundle(fit, block, self.root)
        old = wire_ids(self.root)[0, 'take-B:pair-right']
        tick = 251 - block.start
        window = dict(t_start=tick, t_stop=tick+1)
        write_rows(self.journal, command(1, 'RequestDeleteEvent', category='physical', event_id=old, **window),
                   command(2, 'RequestRescueSpike', category='physical', segment_id=0, sample_index=tick,
                           target_unit_idx=1, **window))
        result = import_curation(fit, self.root, allow_deferred_physical=True, blocks=block)
        deletion, rescue = (row['payload'] for row in result.refit_receipts)
        self.assertEqual(deletion['replaced_event_ids'], [old])
        self.assertEqual(rescue['replaced_event_ids'], [])
        self.assertEqual(rescue['residual_l2_before'], deletion['residual_l2_after'])
        self.assertLess(rescue['residual_l2_after'], rescue['residual_l2_before'])
        event, = rescue['new_events']
        self.assertEqual(event['sample_index'], tick)
        name = result.event_ids[event['event_id']]
        native = next(e for e in result.fit.refinement.events if e.event_id == name)
        self.assertEqual(native.sample_index, 251)
        self.assertEqual(native.time_seconds, block.clock.seconds(251, event['fractional_offset']))

    def test_overlapping_deletions_preserve_pending_targets_and_replay(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        pair = [ids[1, 'take-B:pair-left'], ids[1, 'take-B:pair-right']]
        requests = [command(seq, 'RequestDeleteEvent', category='physical', event_id=key, t_start=244, t_stop=255)
                    for seq, key in enumerate(pair, 1)]
        write_rows(self.journal, *requests)
        result = import_curation(self.fits, self.root, allow_deferred_physical=True)
        first, second = result.refit_receipts
        for key, receipt in zip(pair, result.refit_receipts, strict=True):
            self.assertEqual(receipt['payload']['replaced_event_ids'], [key])
            self.assertEqual(receipt['payload']['new_events'], [])
            self.assertNotIn(key, result.unit_assignments)
        self.assertEqual(first['payload']['residual_l2_after'], second['payload']['residual_l2_before'])
        for records in ((first, second), (requests[0], first, dict(requests[1], seq=4), dict(second, seq=5))):
            write_rows(self.journal, *records)
            replay = import_curation(self.fits, self.root)
            self.assertEqual(replay.fit[1].refinement.events, result.fit[1].refinement.events)

    def test_deletion_requires_more_than_replacing_the_event_id(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        key = ids[1, 'take-B:pair-right']
        request = command(1, 'RequestDeleteEvent', category='physical', event_id=key)
        patch = recorded_patch(self.root, 2)
        event, = patch['payload']['new_events']
        for tick in (251, 250, 252):
            with self.subTest(tick=tick):
                row = patch
                if tick != 251:
                    payload = dict(patch['payload'], t_start=250, t_stop=253,
                                   new_events=[dict(event, sample_index=tick)])
                    payload['patch_sha256'] = patch_checksum(payload)
                    row = dict(patch, payload=payload)
                write_rows(self.journal, request, row)
                with self.assertRaises(CurationImportError) as error:
                    import_curation(self.fits, self.root)
                self.assertEqual((error.exception.code, error.exception.seq), ('physical_edit', 1))

        # A true deletion may still refit the other member under a fresh ID.
        window = dict(segment_id=1, t_start=244, t_stop=255)
        deleted = refit_window(self.root, forbidden_event_ids=[key], **window)
        write_rows(self.journal, request, command(2, 'ApplyRefitPatch', category='physical', **window, **vars(deleted)))
        replay = import_curation(self.fits, self.root)
        survivor, = deleted.new_events
        self.assertNotIn(key, replay.unit_assignments)
        self.assertEqual(replay.unit_assignments[survivor['event_id']], 0)

    def test_deletion_allows_a_nearby_survivor_of_the_same_template(self):
        fit, block = self.fits[1], self.blocks[1]
        right = next(e for e in fit.refinement.events if e.event_id == 'take-B:pair-right')
        extra = replace(right, event_id='neighbor', sample_index=250,
                        time_seconds=block.clock.seconds(250, right.fractional_offset))
        fit = replace(fit, seeds=fit.seeds + (extra,),
                      refinement=replace(fit.refinement, events=fit.refinement.events + (extra,)))
        export_bundle(fit, block, self.root)
        key = wire_ids(self.root)[0, 'neighbor']
        request = command(1, 'RequestDeleteEvent', category='physical', event_id=key, t_start=250, t_stop=252)
        write_rows(self.journal, request)
        result = import_curation(fit, self.root, allow_deferred_physical=True)
        receipt, = result.refit_receipts
        survivor, = receipt['payload']['new_events']
        self.assertEqual((survivor['sample_index'], survivor['template_version_idx']), (251, 2))
        write_rows(self.journal, request, receipt)
        self.assertEqual(import_curation(fit, self.root).fit.refinement.events, result.fit.refinement.events)

    def test_rescue_inherits_only_the_fixed_split_neighbors_template(self):
        export_bundle(self.fits, self.blocks, self.root)
        key = wire_ids(self.root)[1, 'take-B:pair-left']
        split = command(1, 'SplitUnit', source_unit_idx=0, event_ids=[key], new_unit_idx=37)
        rescue = command(2, 'RequestRescueSpike', category='physical', segment_id=1, sample_index=249,
                         target_unit_idx=37, t_start=249, t_stop=250)
        write_rows(self.journal, split, rescue)
        result = import_curation(self.fits, self.root, allow_deferred_physical=True)
        receipt, = result.refit_receipts
        payload = receipt['payload']
        self.assertEqual(payload['replaced_event_ids'], [])
        event, = payload['new_events']
        self.assertEqual((event['unit_idx'], event['template_version_idx']), (37, 0))
        write_rows(self.journal, split, rescue, receipt)
        replay = import_curation(self.fits, self.root)
        self.assertEqual(replay.fit[1].refinement.events, result.fit[1].refinement.events)
        self.assertEqual(replay.unit_assignments[key], 37)
        forged = dict(payload, new_events=[dict(event, template_version_idx=1)])
        forged['patch_sha256'] = patch_checksum(forged)
        write_rows(self.journal, split, dict(receipt, payload=forged))
        with self.assertRaisesRegex(CurationImportError, 'unit/template mismatch'):
            import_curation(self.fits, self.root)

    def test_promotion_preserves_rejected_template_version_on_solve_and_replay(self):
        export_bundle(self.fits, self.blocks, self.root)
        seed = wire_ids(self.root)[0, 'take-A:rival']
        request = command(1, 'PromoteAbstention', category='physical', component_id=0, seed_id=seed,
                          t_start=96, t_stop=97)
        write_rows(self.journal, request)
        result = import_curation(self.fits, self.root, allow_deferred_physical=True)
        receipt, = result.refit_receipts
        self.assertIn((0, 1), [(e['unit_idx'], e['template_version_idx']) for e in receipt['payload']['new_events']])
        write_rows(self.journal, request, receipt)
        replay = import_curation(self.fits, self.root)
        self.assertEqual(replay.fit[0].refinement.events, result.fit[0].refinement.events)

        # Same unit and tick, but only the first version was refit.
        window = dict(segment_id=0, t_start=96, t_stop=97)
        ordinary = refit_window(self.root, **window)
        event, = ordinary.new_events
        self.assertEqual((event['unit_idx'], event['template_version_idx']), (0, 0))
        write_rows(self.journal, request, command(2, 'ApplyRefitPatch', category='physical', **window, **vars(ordinary)))
        with self.assertRaises(CurationImportError) as error:
            import_curation(self.fits, self.root)
        self.assertEqual((error.exception.code, error.exception.seq), ('physical_edit', 1))

    def test_only_immediate_matching_patch_satisfies_request(self):
        export_bundle(self.fits, self.blocks, self.root)
        patch = recorded_patch(self.root, 3)
        rescue = command(1, 'RequestRescueSpike', category='physical', segment_id=1,
                         sample_index=251, target_unit_idx=1)
        wrong_unit = dict(rescue, payload=dict(rescue['payload'], target_unit_idx=0))
        label = command(2, 'LabelUnit', unit_idx=0, label='good')
        for rows in ((wrong_unit, patch), (rescue,)):
            with self.subTest(rows=rows):
                write_rows(self.journal, *rows)
                with self.assertRaises(CurationImportError) as error:
                    import_curation(self.fits, self.root)
                self.assertEqual((error.exception.code, error.exception.seq), ('physical_edit', 1))
        # A matching ApplyRefitPatch after an intervening topological edit resolves the pending request.
        write_rows(self.journal, rescue, label, patch)
        resolved = import_curation(self.fits, self.root)
        self.assertEqual(resolved.labels.get(0), 'good')

    def test_invalid_physical_targets_and_windows(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        rescue = dict(segment_id=1, sample_index=164, target_unit_idx=1)
        invalid = [('RequestDeleteEvent', dict(event_id=i)) for i in
                   (LARGE_ID, ids[0, 'take-A:weak'], float(ids[0, 'take-A:right']))]
        invalid.extend([('PromoteAbstention', dict(component_id=99)),
                        ('PromoteAbstention', dict(component_id=1, seed_id=ids[0, 'take-A:right']))])
        for change in (dict(segment_id=2), dict(sample_index=448), dict(target_unit_idx=99), dict(channel_hint=4),
                       dict(t_start=100, t_stop=164), dict(t_start=164, t_stop=449), dict(t_start=164)):
            invalid.append(('RequestRescueSpike', dict(rescue, **change)))
        for kind, payload in invalid:
            with self.subTest(kind=kind, payload=payload):
                write_rows(self.journal, command(1, kind, category='physical', **payload))
                with self.assertRaises(CurationImportError) as error:
                    import_curation(self.fits, self.root, allow_deferred_physical=True)
                self.assertEqual((error.exception.code, error.exception.kind), ('invalid_command', kind))

    def test_refit_patch_checksum_nonfinite_and_rehashed_invalid_rows(self):
        export_bundle(self.fits, self.blocks, self.root)
        ids = wire_ids(self.root)
        patch = recorded_patch(self.root, 2)
        p = patch['payload']
        event, = p['new_events']
        old = ids[1, 'take-B:pair-right']
        self.assertEqual(event['event_id'], LARGE_ID)
        self.assertEqual(p['replaced_event_ids'], [old])

        def reject(payload, reason=None):
            write_rows(self.journal, command(1, 'LabelUnit', unit_idx=0, label='good'), dict(patch, payload=payload))
            with self.assertRaises(CurationImportError) as error:
                import_curation(self.fits, self.root)
            self.assertEqual((error.exception.code, error.exception.line), ('invalid_command', 2))
            if reason:
                self.assertIn(reason, error.exception.message)

        reject(dict(p, residual_l2_after=p['residual_l2_after']+1), 'patch_sha256')
        reject(dict(p, residual_l2_before=float('inf')), 'nonfinite')
        reject(dict(p, new_events=[dict(event, amplitude_rel=float('nan'))]), 'nonfinite')
        # Recompute the digest so each forged patch reaches semantic validation.
        bad = [dict(segment_id=2), dict(t_start=-1), dict(t_stop=251), dict(t_stop=449),
               dict(residual_l2_after=-1), dict(replaced_event_ids=[old, old]),
               dict(replaced_event_ids=[ids[1, 'take-B:pair-left']]), dict(replaced_event_ids=[LARGE_ID]),
               dict(new_events=[event, event]), dict(alternatives=[dict(p['alternatives'][0], seed_ids=[99])])]
        for change in (dict(event_id=old), dict(event_id=2**63), dict(event_id=float(LARGE_ID)),
                       dict(segment_id=0), dict(sample_index=252), dict(fractional_offset=.5),
                       dict(amplitude_rel=0), dict(unit_idx=0), dict(template_version_idx=3), dict(component_id=1)):
            bad.append(dict(new_events=[dict(event, **change)]))
        for change in bad:
            with self.subTest(change=change):
                payload = dict(p, **change)
                reject(dict(payload, patch_sha256=patch_checksum(payload)))

    def test_refit_request_and_patch_window_limit_is_200_ms(self):
        fit, block = self.fits[0], self.blocks[0]
        limit = int(.2*block.clock.rate_hz)
        stop = 98 + limit
        # Keep the over-limit endpoint inside the segment.
        pad = ((0, stop+1-len(block.raw)), (0, 0))
        block = replace(block, clock=replace(block.clock, length=stop+1),
                        raw=np.pad(block.raw, pad), valid=np.pad(block.valid, pad, constant_values=True))
        export_bundle(fit, block, self.root)
        key = wire_ids(self.root)[0, 'take-A:right']
        request = command(1, 'RequestDeleteEvent', category='physical', event_id=key, t_start=98, t_stop=stop)
        write_rows(self.journal, request)
        result = import_curation(fit, self.root, blocks=block, allow_deferred_physical=True)
        patch, = result.refit_receipts
        self.assertEqual(patch['payload']['t_stop']-patch['payload']['t_start'], limit)
        write_rows(self.journal, patch)
        self.assertNotIn(key, import_curation(fit, self.root).unit_assignments)
        for row in (request, patch):
            with self.subTest(kind=row['kind']):
                payload = dict(row['payload'], t_stop=stop+1)
                if row is patch:
                    payload['patch_sha256'] = patch_checksum(payload)
                write_rows(self.journal, dict(row, payload=payload))
                with self.assertRaises(CurationImportError) as error:
                    import_curation(fit, self.root, blocks=block, allow_deferred_physical=True)
                self.assertEqual(error.exception.code, 'invalid_command')

    def cli(self, *args, error=None):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            if error is None:
                self.assertEqual(main(list(map(str, args))), 0)
                return json.loads(out.getvalue())
            with self.assertRaises(SystemExit) as failure:
                main(list(map(str, args)))
        self.assertNotEqual(failure.exception.code, 0)
        self.assertIn(error, err.getvalue())
        self.assertEqual(out.getvalue(), '')

    def test_cli_export_preserves_geometry_and_rejects_ambiguous_metadata(self):
        path = self.root.parent / 'metadata.json'
        args = ('export', self.root, '--factory', FACTORY, '--metadata', path)
        for raw, error in [('[]', 'JSON object'), ('{"x":1,"x":2}', 'duplicate JSON key'),
                           ('{"x":NaN}', 'nonfinite'), ('{"channel_positions_um":[[1,2]]}', 'positions')]:
            path.write_text(raw)
            self.cli(*args, error=error)
            self.assertFalse(self.root.exists())
        path.write_text(json.dumps(dict(channel_positions_um=POSITIONS_UM, session='two segments')))
        self.cli(*args)
        manifest = self.cli('validate', self.root)
        self.assertTrue(manifest['channel_positions_known'])
        self.assertEqual(manifest['channel_positions_um'], POSITIONS_UM)
        self.assertEqual(manifest['metadata'], {'session': 'two segments'})

    def test_cli_export_validate_and_errors(self):
        self.cli('validate', self.root, error='invalid bundle')
        self.cli('export', self.root, error='--factory')
        self.cli('export', self.root, '--factory', 'not-a-factory', error='module:callable')
        self.cli('export', self.root, '--factory', 'builtins:None', error='not callable')
        self.cli('export', self.root, '--factory', 'builtins:tuple', error='must return')
        output = self.cli('export', self.root, '--factory', FACTORY)
        self.assertEqual(Path(output['output']), self.root.resolve())
        self.assertEqual(self.cli('validate', self.root), validate_bundle(self.root))
        self.cli('export', self.root, '--factory', FACTORY, error='nonempty')
        self.cli('import', self.root, error='--factory')
        (self.root / 'templates.npy').write_bytes(b'changed')
        self.cli('validate', self.root, error='templates_sha256')
        self.cli('import', self.root, '--factory', FACTORY, error='invalid_bundle')

    def test_cli_rejects_truncation_and_invalid_manifest_before_replay(self):
        export_bundle(self.fits, self.blocks, self.root)
        manifest = self.root / 'manifest.json'
        segment = self.root / 'segments/seg_0000.f32'
        bad_digest = read_json(manifest)
        bad_digest['invariants']['events_sha256'] = '0' * 64
        for path, data, error in (
            (segment, segment.read_bytes()[:-1], 'voltage size'),
            (manifest, json.dumps(bad_digest).encode(), 'events_sha256 mismatch'),
            (manifest, b'{"schema":', 'invalid bundle'),
            (manifest, b'{"schema":"x","schema":"y"}', 'duplicate JSON key'),
            (manifest, b'{"schema":"unknown"}', 'invalid bundle schema'),
        ):
            with self.subTest(error=error):
                original = path.read_bytes()
                path.write_bytes(data)
                self.cli('validate', self.root, error=error)
                self.cli('import', self.root, '--factory', FACTORY, error='invalid_bundle')
                path.write_bytes(original)

    def test_cli_malformed_journal_reports_line_without_partial_replay(self):
        export_bundle(self.fits, self.blocks, self.root)
        first = json.dumps(command(1, 'LabelUnit', unit_idx=0, label='good'))
        for bad in ('{"seq":2', '{"seq":2,"seq":3}', '[]', '{"seq":NaN}'):
            with self.subTest(bad=bad):
                self.journal.write_text(first + '\n' + bad + '\n')
                before = snapshot(self.root)
                self.cli('import', self.root, '--factory', FACTORY, error='invalid_command line 2')
                self.assertEqual(snapshot(self.root), before)

    def test_cli_import_default_and_explicit_journal(self):
        generate_fixture(self.root)
        before = snapshot(self.root)
        args = ('import', self.root, '--factory', FACTORY)
        result = self.cli(*args)
        self.assertEqual(result['labels'], {'0': 'good'})
        event = wire_ids(self.root)[0, 'take-A:right']
        journal = self.root.parent / 'edits.jsonl'
        # The recorded patch activates a real wire ID outside binary64 precision.
        patch = recorded_patch(self.root, 3)
        request = command(4, 'RequestDeleteEvent', category='physical', event_id=LARGE_ID, t_start=251, t_stop=252)
        write_rows(journal, command(1, 'SplitUnit', source_unit_idx=1, event_ids=[event], new_unit_idx=6),
                   command(2, 'SetNote', target_kind='event', target_id=event, text='inspect'), patch, request)
        self.cli(*args, '--journal', journal, '--allow', error='unrecognized arguments')
        self.cli(*args, '--journal', journal, error='physical_edit')
        result = self.cli(*args, '--journal', journal, '--allow-deferred-physical')
        self.assertEqual(result['labels'], {})
        self.assertEqual(result['deferred_physical'], [request])
        receipt, = result['refit_receipts']
        self.assertEqual(receipt['kind'], 'ApplyRefitPatch')
        self.assertEqual(receipt['payload']['replaced_event_ids'], [LARGE_ID])
        self.assertNotIn(LARGE_ID, {r['event_id'] for r in result['assignments']})
        self.assertEqual(result['notes'][0]['target_id'], event)
        self.assertEqual(result['notes'][0]['text'], 'inspect')
        moved = [r for r in result['assignments'] if r['unit_idx'] == 6]
        self.assertEqual(moved, [dict(event_id=event, source_event_id='take-A:right', segment_id=0,
                                     unit_idx=6, template_version_idx=2)])
        self.assertIs(type(moved[0]['event_id']), int)
        self.assertEqual(snapshot(self.root), before)
