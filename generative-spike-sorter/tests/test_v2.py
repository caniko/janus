import hashlib
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gensort import contracts as v2, core, io, legacy_v1


class Boundary(unittest.TestCase):
    def test_positions_and_masks(self):
        clock = v2.Clock('b', 'source', 3, 10., 2.)
        self.assertEqual(v2.canonical(1.5), (2, -.5))
        self.assertEqual(clock.seconds(*v2.canonical(1.5)), 10.75)
        for q in (-.1, 2.5, 3.):
            with self.assertRaises(ValueError):
                clock.seconds(*v2.canonical(q))
        block = v2.Block(clock, 1, ('x',), ('t',), np.array([[2.], [np.inf]]),
                         np.array([[True], [False]]), (.25,), (-.1,))
        np.testing.assert_equal(block.voltage(), [[.4], [np.nan]])
        for bad in [dict(valid=~block.valid), dict(gain_uv=(0,)), dict(channel_ids=('x','x')),
                    dict(start=2), dict(valid=np.ones((2, 1))), dict(offset_uv=(np.nan,))]:
            with self.assertRaises(ValueError):
                replace(block, **bad)

    def test_frozen_bank_roundtrip(self):
        with tempfile.TemporaryDirectory() as path:
            a, b = Path(path)/'events.npz', Path(path)/'bank.npz'
            segments = (core.Segment(0, 20, 1.), core.Segment(20, 50, 5.))
            rec = core.Recording(np.zeros((50,1)), np.ones((50,1), bool), np.ones(1), 1000., segments)
            bank = core.normalize_templates(np.array([[[0.], [1.], [-3.], [2.], [0.]]]))
            original = (core.Event(0, 10, .25, 0.), core.Event(0, 30, -.25, 30.))
            io.save_templates(b, bank)
            io.save_events(a, original, rec, bank)
            groups = {'7': 'x'}
            kwargs = dict(channel_groups=groups, baselines_uv=(20.,), calibration_id='fixed')
            with self.assertRaises(ValueError):
                legacy_v1.promote(a, b, rec, template_sha256='0'*64, **kwargs)
            data, clocks, shapes, inactive = legacy_v1.promote(
                a, b, rec, template_sha256=hashlib.sha256(b.read_bytes()).hexdigest(), **kwargs)
            self.assertTrue(inactive[0][0].endswith(':0'))
            (u,), (e,) = v2.parse(json.loads(json.dumps(data)), clocks, groups)
            self.assertEqual((e.sample_index, e.amplitude_rel, e.time_seconds), (10, 1.5, 5.00975))
            _, _, s = core.event_stencil(shapes[0], original[1])
            np.testing.assert_allclose(s*e.amplitude_rel*u.baseline_amplitude_uv,
                                       core.synthesize(bank, original, 50, segments)[27:34])
            for k, values in [('events', dict(amplitude_uv=30., amplitude_rel=0., sample_index=30,
                                              fractional_offset=.5, time_seconds=5., clock_id='other',
                                              template_version='other', migration_scope='reference_v1_fixture_only')),
                              ('units', dict(baseline_amplitude_uv=np.inf, amplitude_gauge_id='bad',
                                             support_channel_ids=['8'], reference_grid_id=''))]:
                for name, value in values.items():
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        v2.parse(data | {k: [data[k][0] | {name: value}]}, clocks, groups)
            with self.assertRaises(ValueError):
                v2.parse(legacy_v1.load_events_v1(a, rec).as_npz_fields(), clocks, groups)
