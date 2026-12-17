"""Fabricated counts, handoff metadata and sample indices. No recording inputs."""
from argparse import Namespace
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from scripts import check_adr32 as gate
from scripts.kiasort_handoff import export_kiasort as export


def score(tp, total=100):
    return dict(reference=total, mapped_events=total, tp=tp, sha256='a'*64)


class Margins(unittest.TestCase):
    def setUp(self):
        self.panel = {i: {a: score(75 if a == 'production' else 70) for a in gate.LOCAL}
                      for i in range(16)}

    def compare(self, arms=gate.LOCAL):
        return gate.compare(self.panel, range(11), arms)

    def test_exact_floor_and_official_maximum(self):
        self.assertEqual(self.compare()['blockers'], [])
        for row in self.panel.values():
            row['kiasort'] = score(71)
        result = self.compare(gate.LOCAL + ('kiasort',))
        self.assertEqual(result['mean_floor'], '19/25')
        self.assertEqual(result['blockers'], ['identifiable_mean'])

    def test_pool_counts_and_reject_ties_independently(self):
        self.panel[15]['lupin']['tp'] = 100
        for row in self.panel[15].values():
            for k in ('tp', 'reference', 'mapped_events'):
                row[k] *= 3
        result = self.compare()
        self.assertEqual(result['pooled']['all']['lupin'], '3/4')
        self.assertIn('pooled.all.lupin', result['blockers'])
        self.assertNotIn('pooled.identifiable.lupin', result['blockers'])
        for i in range(11):
            self.panel[i]['kilosort4']['tp'] = 75
        self.assertIn('pooled.identifiable.kilosort4', self.compare()['blockers'])

    def test_eight_inclusive_wins_and_catastrophe_on_nonidentifiable_cell(self):
        for i in range(4):
            self.panel[i]['lupin']['tp'] = 79
        self.assertIn('within_three', self.compare()['blockers'])
        self.panel[3]['lupin']['tp'] = 78
        self.assertNotIn('within_three', self.compare()['blockers'])
        self.panel[12] = {a: score(30 if a == 'production' else 50) for a in gate.LOCAL}
        self.panel[12]['production']['same_mapping_05'] = {'tp': 100}
        self.assertEqual(self.compare()['catastrophes'], [12])
        self.panel[12]['production']['tp'] = 31
        self.assertEqual(self.compare()['catastrophes'], [])

    def test_invalid_or_unmatched_counts(self):
        for changes in (dict(tp=True), dict(tp=101), dict(reference=105), dict(mapped_events=-2),
                        dict(fp=9), dict(tp=100, fp=False), dict(tp=99, fn=True)):
            self.panel[1]['production'] = score(75) | changes
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.compare()


class Receipts(unittest.TestCase):
    def test_missing_arms_changed_replay_and_incomplete_panel_cannot_qualify(self):
        keys = [a['key'] for a in json.loads(gate.MANIFEST.read_bytes())]
        cells = {k: dict(reference_sha256=gate.ingest.REFERENCES[k][1],
                         scores={a: score(90 if a == 'production' else 50) for a in gate.LOCAL}) for k in keys}
        data = dict(manifest_sha256=sha256(gate.MANIFEST.read_bytes()).hexdigest(), cells=cells)
        with tempfile.TemporaryDirectory() as d:
            original, repeat = Path(d)/'one', Path(d)/'two'
            original.write_text(json.dumps(data))
            result = gate.check([original], [], None)
            self.assertFalse(result['opened_pass'] or result['ship'])
            self.assertTrue({'official_kiasort', 'second_replay', 'missing_evidence'} <= set(result['blockers']))
            with self.assertRaisesRegex(ValueError, 'separate matching'):
                gate.check([original, original], [], None)
            repeat.write_text(json.dumps(data))
            self.assertNotIn('second_replay', gate.check([original, repeat], [], None)['blockers'])
            for change in (dict(tp=49), dict(mapped_events=101), dict(sha256='invalid')):
                altered = deepcopy(data)
                altered['cells'][keys[-1]]['scores']['lupin'].update(change)
                repeat.write_text(json.dumps(altered))
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'prediction'):
                    gate.check([original, repeat], [], None)
            for key in ('manifest_sha256', 'cells'):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'all cells'):
                    repeat.write_text(json.dumps(data | {key: None}))
                    gate.check([repeat], [], None)
            cells[keys[-1]]['scores']['lupin']['sha256'] = 'b'*64
            repeat.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'matching prediction'):
                gate.check([original, repeat], [], None)
            cells[keys[-1]]['reference_sha256'] = cells[keys[0]]['reference_sha256']
            repeat.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'reference digest'):
                gate.check([repeat], [], None)
            del cells[keys[-1]]
            repeat.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'all cells'):
                gate.check([repeat], [], None)
            repeat.write_text('{"cells": {}, "cells": {}}')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                gate.check([repeat], [], None)

    def test_bad_first_control_cannot_match_an_integer_by_coercion(self):
        cells = {key: dict(reference_sha256=digest, scores={a: score(80) for a in gate.LOCAL})
                 for key, (_, digest) in gate.ingest.REFERENCES.items()}
        noise = {k: {'production': 0} for k in gate.NOISE}
        data = dict(manifest_sha256=sha256(gate.MANIFEST.read_bytes()).hexdigest(),
                    cells=cells, controls=dict(noise=noise))
        with tempfile.TemporaryDirectory() as d:
            original, repeat = Path(d)/'one', Path(d)/'two'
            repeat.write_text(json.dumps(data))
            noise['white:0']['production'] = False
            original.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'matching prediction'):
                gate.check([original, repeat], [], None)

    def test_controls_tests_and_literal_review(self):
        noise = {k: {'production': 0} for k in gate.NOISE}
        montague = {k: {'production': dict(f1=Fraction(89, 100), burst=Fraction(97, 100))}
                    for k in ('730217', '730219')}
        controls = dict(noise=noise, montague=montague)
        evidence = dict(report_sha256=['a'*64, 'b'*64], candidate_diff_sha256='c'*64,
                        cpu_threads=[1, 1], metric='primary', tests=dict(passed=162, failed=0, errors=0, skipped=0),
                        parity={k: [n, n] for k, n in gate.PARITY.items()}, review=dict(model='Gemini 4 Neon',
                            effort='high', diff_sha256='c'*64, verdict='VERDICT: APPROVE'))
        blockers = []
        gate._controls(controls, blockers)
        gate._evidence(evidence, evidence['report_sha256'], 'primary', blockers)
        self.assertEqual(blockers, [])
        noise['unrelated'] = noise.pop('white:0')
        gate._controls(controls, blockers)
        self.assertEqual(blockers, ['noise'])
        blockers.clear()
        noise['white:0'] = noise.pop('unrelated')
        noise['white:0']['production'] = 1
        montague['730219']['production']['burst'] -= Fraction(1, 10**20)
        evidence['tests']['skipped'] = 1
        evidence['parity']['shared_transient'][0] = 299
        evidence['review']['diff_sha256'] = 'd'*64
        gate._controls(controls, blockers)
        gate._evidence(evidence, evidence['report_sha256'], 'primary', blockers)
        self.assertEqual(set(blockers), {'noise', 'montague.730219.burst', 'tests', 'parity.shared_transient',
                                         'literal_diff_review'})


class OfficialHandoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        manifest = root / 'manifest.json'
        self.asset = dict(key='x', source_sha256='a'*64, xyz_sha256='b'*64, channels=4,
                          sample_rate_hz=30000, slice=[0, 900000])
        manifest.write_text(json.dumps([self.asset]))
        self.digest = sha256(manifest.read_bytes()).hexdigest()
        self.enterContext(patch.object(gate.ingest, 'OPENED', manifest))
        self.enterContext(patch.object(gate.ingest, 'REFERENCES', {'x': (root, 'c'*64)}))
        self.args = Namespace(archive=root/'handoff.json', mode='opened', manifest=None)
        pin = gate.ingest.PIN
        self.policy = json.loads((gate.ROOT / 'planning/state.json').read_bytes())['release_policy']['kiasort']
        self.row = dict(key='x', profile='adr33_30_chunks', reference_access=False, kiasort_commit=pin,
                        replay_id='00000000-0000-4000-8000-000000000001',
                        writer=dict(completed=True, spike_idx=100, unifiedLabels=100),
                        sample_rate_hz=30000, wall_seconds=1.5,
                        matlab_version='24.2.0.3361896 (R2024b) Update 10', umap_version='test',
                        python_version='test', kiasort_git_sha=pin, source_sha256=self.asset['source_sha256'],
                        xyz_sha256=self.asset['xyz_sha256'], overrides=dict(numChannels=4, samplingFrequency=30000,
                            dataType='int16', useGPU=False, parallelProcessing=False, umapSeed=0, numSampleChunks=30))
        self.run = dict(mode='opened', manifest_sha256=self.digest, kiasort_commit=pin,
                        archive_sha256='e'*64, trains_sha256='f'*64, receipts={'x': self.row},
                        scores={'x': dict(score(70), reference_sha256='c'*64)})

    def official(self, repeat):
        return gate._official([self.run, repeat], self.policy, self.digest, [self.asset])

    def repeat(self):
        repeat = deepcopy(self.run)
        repeat['archive_sha256'] = 'd'*64
        repeat['receipts']['x']['wall_seconds'] = 2
        repeat['receipts']['x']['replay_id'] = '00000000-0000-4000-8000-000000000002'
        return repeat

    def test_short_input_registration_and_diagnostic_overrides(self):
        repeat = self.repeat()
        self.assertEqual(self.official(repeat), self.run['scores'])
        for field in ('replay_id', 'archive_sha256'):
            copy = self.repeat()
            if field == 'replay_id':
                copy['receipts']['x'][field] = self.row[field]
            else:
                copy[field] = self.run[field]
            with self.assertRaisesRegex(ValueError, 'fresh'):
                self.official(copy)
        accepted = self.policy['short_input_resolution']
        for registration in ({}, dict(accepted, status='proposed'), dict(accepted, pin='bad'),
                             dict(accepted, numSampleChunks=300), dict(accepted, minimum_matlab='R2022b'),
                             dict(accepted, profile='diagnostic_30_chunks'), dict(accepted, upstream_issue='')):
            self.policy['short_input_resolution'] = registration
            with self.subTest(registration=registration), self.assertRaisesRegex(ValueError, 'registered'):
                self.official(repeat)

    def test_ingest_and_checker_reject_nonqualifying_provenance(self):
        for change in (dict(source_sha256='d'*64), dict(xyz_sha256='d'*64), dict(reference_access=0),
                       dict(reference_access=True), dict(matlab_version=' '), dict(kiasort_git_sha='0'*40),
                       dict(kiasort_commit='0'*40), dict(sample_rate_hz=15000), dict(profile='diagnostic_30_chunks'),
                       dict(profile='defaults'), dict(matlab_version='9.13.0 (R2022b) Update 10'),
                       dict(matlab_version='24.1.0 (R2024a)'), dict(replay_id=''),
                       dict(wall_seconds=True), dict(wall_seconds=0), dict(wall_seconds=None),
                       *(dict(overrides=self.row['overrides'] | override) for override in
                         (dict(numSampleChunks=300), dict(numSampleChunks=30.0), dict(sampleChunkDuration=1),
                          dict(umapSeed=False), dict(useGPU=0)))):
            with self.subTest(change=change):
                row = self.row | change
                self.args.archive.write_text(json.dumps([dict(row, trains={})]))
                with self.assertRaisesRegex(ValueError, 'nonqualifying'):
                    gate.ingest.ingest(self.args)
                with self.assertRaisesRegex(ValueError, 'nonqualifying'):
                    self.official(dict(self.run, receipts={'x': row}))

    def test_ingest_rejects_malformed_or_incomplete_archive_before_scoring(self):
        for raw in ('[', '{}', '[]', '[null]', '[{"key":1}]', '[{"key":"x","key":"y"}]',
                    '[{"key":"x"},{"key":"x"}]', '[{"key":"missing"}]', '[{"key":"x"},{"key":"extra"}]'):
            self.args.archive.write_text(raw)
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                gate.ingest.ingest(self.args)

    def test_train_format_and_half_open_crop(self):
        valid = {'u0': [299, 300, 301, 899699, 899700], 'u2': [401]}
        self.assertEqual(gate.ingest.verify(dict(self.row, trains=valid), self.asset),
                         {'u0': [150, 150.5, 449849.5], 'u2': [200.5]})
        for trains in (None, [], {'x': [300]}, {'u1': []}, {'u2': 300}, {'u2': [True]},
                       {'u2': [-1]}, {'u2': [900000]}, {'u2': [300, 300]}, {'u2': [301, 300]}):
            with self.subTest(trains=trains), self.assertRaises(ValueError):
                gate.ingest.verify(dict(self.row, trains=trains), self.asset)

    def test_official_panel_prediction_and_reference_bindings(self):
        for change in (dict(mode='other'), dict(manifest_sha256='a'*64), dict(kiasort_commit='b'*40),
                       dict(archive_sha256=''), dict(trains_sha256=None), dict(receipts={}),
                       dict(scores={}), dict(scores={'x': None}), dict(receipts={'x': None})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.official(self.run | change)
        for change in (dict(reference_sha256='b'*64), dict(reference_sha256=None), dict(sha256='bad'),
                       dict(tp=True), dict(mapped_events=1)):
            # Even identical errors in both receipts must fail.
            with self.subTest(change=change), patch.dict(self.run['scores']['x'], change):
                with self.assertRaises(ValueError):
                    self.official(deepcopy(self.run))

    def test_official_replays_must_match_predictions_scores_and_versions(self):
        for change in (dict(trains_sha256='b'*64), dict(receipts={'x': dict(self.row, python_version='other')}),
                       dict(scores={'x': self.run['scores']['x'] | dict(tp=71)}),
                       dict(scores={'x': self.run['scores']['x'] | dict(sha256='d'*64)})):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'different official replays'):
                self.official(self.run | change)

    def export(self, n, **changes):
        row = dict(self.row, writer=dict(completed=True, spike_idx=n, unifiedLabels=n))
        row.update(changes)
        return json.loads(export.export_row(self.args.archive.parent, json.dumps(row)))

    def pair(self, samples, labels):
        folder = self.args.archive.parent / 'RES_Sorted'
        folder.mkdir(exist_ok=True)
        for name, data in [('spike_idx', samples), ('unifiedLabels', labels)]:
            with h5py.File(folder / f'{name}.h5', 'w') as f:
                f.create_dataset(name, data=data)

    def empty_score(self, row):
        self.assertEqual(gate.ingest.verify(row, self.asset), {})
        self.run['receipts']['x'] = {k: v for k, v in row.items() if k != 'trains'}
        self.run['scores']['x'].update(mapped_events=0, tp=0, trains=0, events=0, mapping=None,
                                      sha256=sha256(b'{}').hexdigest())
        self.assertEqual(self.official(self.repeat()), self.run['scores'])

    def test_million_writer_rows_require_integer_json_tokens(self):
        def receipt(indices, labels):
            return json.loads('{"writer":{"completed":true,"spike_idx":%s,"unifiedLabels":%s}}'
                              % (indices, labels))

        for count in (1_000_000, 1_234_567):
            self.assertEqual(export.writer_rows(receipt(count, count)), count)
        for counts in (('1e+06', 1000000), (1000000, '1e+06'), ('1e+06', '1e+06')):
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, 'writer counts'):
                export.writer_rows(receipt(*counts))

    def test_standalone_cli_reports_each_archive_and_canonical_train_hash(self):
        root = self.args.archive.parent
        assets = json.loads(gate.MANIFEST.read_bytes())
        trains = {a['key']: {'u0': [300, 899699]} for a in assets}
        trains['boyden509'] = {}
        digest = sha256(json.dumps(trains, sort_keys=True).encode()).hexdigest()
        expected = []
        for i, receipt in enumerate((self.row, self.repeat()['receipts']['x']), 1):
            path = Path(f'replay{i}') / 'handoff.json'
            (root / path.parent).mkdir()
            rows = []
            for key, predictions in trains.items():
                count = 1_000_000 if predictions else 0
                row = dict(receipt, key=key, trains=predictions,
                           writer=dict(completed=True, spike_idx=count, unifiedLabels=count))
                if not predictions:
                    row['zero_units'] = dict(kind='writer_empty', rows=0)
                rows.append(row)
            data = json.dumps(rows, indent=i).encode()
            (root / path).write_bytes(data)
            expected.append(f'{path} archive {sha256(data).hexdigest()} trains {digest}')
        result = subprocess.run([sys.executable, export.__file__], cwd=root,
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.splitlines(), expected)

    def test_writer_zero_requires_normal_completion_and_empty_directory(self):
        with self.assertRaises(ValueError):
            self.export(0)
        folder = self.args.archive.parent / 'RES_Sorted'
        folder.mkdir()
        row = self.export(0)
        self.assertEqual(row['zero_units'], {'kind': 'writer_empty', 'rows': 0})
        self.empty_score(row)
        with self.assertRaises(ValueError):
            self.export(1)
        for change in (dict(completed=False), dict(completed=1), dict(spike_idx=False),
                       dict(unifiedLabels=1), dict(spike_idx=-1, unifiedLabels=-1), dict(extra=0)):
            writer = row['writer'] | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.export(0, writer=writer)
            with self.assertRaises(ValueError):
                gate.ingest.verify(dict(row, writer=writer), self.asset)
            with patch.dict(self.run['receipts']['x'], writer=writer), self.assertRaises(ValueError):
                self.official(self.repeat())
        for field in ('writer', 'zero_units'):
            with self.assertRaises(ValueError):
                gate.ingest.verify({k: v for k, v in row.items() if k != field}, self.asset)
        for change in (dict(trains={'u0': [300]}), dict(zero_units={'kind': 'writer_empty', 'rows': False}),
                       dict(zero_units={'kind': 'missing', 'rows': 0}), dict(cropped_out_units=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate.ingest.verify(row | change, self.asset)
        for change in (dict(sha256='a'*64), dict(events=1), dict(trains=False), dict(mapping='u1')):
            with patch.dict(self.run['scores']['x'], change), self.assertRaises(ValueError):
                self.official(self.repeat())
        (folder / 'spike_idx.h5').write_bytes(b'')
        with self.assertRaises(ValueError):
            self.export(0)
        (folder / 'unifiedLabels.h5').write_bytes(b'not HDF5')
        with self.assertRaises(OSError):
            self.export(0)

    def test_hdf5_empty_and_negative_only_bind_vector_hashes(self):
        for idx, labels in [([], []), ([1, 900000], [-1, -2])]:
            self.pair(idx, labels)
            row = self.export(len(idx))
            self.empty_score(row)
            proof = row['zero_units']
            self.assertEqual(proof['kind'], 'hdf5')
            for name, data in [('spike_idx', idx), ('unifiedLabels', labels)]:
                field = name + '_sha256'
                self.assertEqual(proof[field], sha256(np.array(data, dtype='<i8')).hexdigest())
                with patch.dict(proof, {field: 'invalid'}), self.assertRaises(ValueError):
                    gate.ingest.verify(row, self.asset)
        repeat = self.repeat()
        repeat['receipts']['x']['zero_units']['spike_idx_sha256'] = 'd'*64
        with self.assertRaisesRegex(ValueError, 'different official'):
            self.official(repeat)

    def test_narrow_dtype_singletons_and_crop_are_not_writer_zero(self):
        self.pair(np.array([[301, 1, 302, 2]], dtype='uint16'), np.array([[0], [1], [0], [-1]], dtype='int8'))
        row = self.export(4, matlab_version='25.1.0 (R2025a)')
        self.assertEqual(row['trains'], {'u0': [300, 301], 'u1': [0]})
        self.assertEqual(gate.ingest.verify(row, self.asset), {'u0': [150, 150.5]})
        self.pair(np.array([1], dtype='uint8'), np.array([3], dtype='uint8'))
        row = self.export(1)
        self.assertNotIn('zero_units', row)
        self.assertEqual(gate.ingest.verify(row, self.asset), {})
        with self.assertRaises(ValueError):
            gate.ingest.verify(dict(row, trains={'u1': [1, 2]}), self.asset)

    def test_bad_hdf5_never_falls_back_to_empty(self):
        for idx, labels in [([1], []), ([0], [-1]), ([900001], [-1]), ([1.5], [0]),
                            ([1], [-1.5]), ([np.nan], [-1]), ([1], [np.inf]), ([1], [-2**53]),
                            ([1], np.array([2**64-1], dtype='uint64')), ([1], [True]), ([1], [b'0']),
                            ([1, 1], [0, 0]), (1, [1]), ([[1, 2], [3, 4]], [0, 0, 0, 0])]:
            self.pair(idx, labels)
            with self.subTest(idx=idx, labels=labels), self.assertRaises(ValueError):
                self.export(np.size(idx))
        self.pair([1], [-1])
        for n in (0, 2):
            with self.assertRaises(ValueError):
                self.export(n)
        with h5py.File(self.args.archive.parent/'RES_Sorted/unifiedLabels.h5', 'w') as f:
            f.create_group('unifiedLabels')
        with self.assertRaises(ValueError):
            self.export(1)
