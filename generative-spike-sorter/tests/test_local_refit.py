from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from gensort.bundle import _open_bundle, export_bundle, reconstruct_voltage
from gensort.inference.local_refit import patch_digest, refit_window
from gensort.inference.wideband import residual
from scripts.generate_sorrel_fixture import make_fixture


class LocalRefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            if key in os.environ:
                cls.addClassCleanup(os.environ.__setitem__, key, os.environ[key])
            else:
                cls.addClassCleanup(os.environ.pop, key, None)
        tmp = TemporaryDirectory(dir='.')
        cls.addClassCleanup(tmp.cleanup)
        fits, blocks = make_fixture()
        cls.fit, cls.block = fits[1], blocks[1]
        cls.root = export_bundle(fits, blocks, Path(tmp.name))
        cls.bundle = _open_bundle(cls.root)
        columns = cls.bundle.data.events
        cls.pair = [{k: v[i].item() for k, v in columns.items()}
                    for i in np.flatnonzero((columns['segment_id'] == 1) & (columns['sample_index'] >= 248))]
        cls.margin = len(cls.fit.coefficients[0])//2+2

    def test_native_bounded_norms_and_outside_neighbor(self):
        # Only the left source may change; the overlapping right source stays in both predictions.
        start, stop = 248, 249
        sl = slice(start-self.margin, stop+self.margin)
        source = self.fit.refinement.events
        left = next(e for e in source if e.sample_index == start)
        index = source.index(left)
        patch = refit_window(self.block, self.fit, t_start=start, t_stop=stop)
        self.assertEqual(patch.replaced_event_ids, [index])
        self.assertAlmostEqual(patch.residual_l2_before, np.linalg.norm(residual(self.block, self.fit)[sl]), places=10)
        event, = patch.new_events
        self.assertEqual(event['sample_index'], start)
        offset = event['fractional_offset']
        updated = replace(left, fractional_offset=offset, amplitude_rel=event['amplitude_rel'],
                          time_seconds=self.block.clock.seconds(start, offset))
        events = source[:index] + (updated,) + source[index+1:]
        after = replace(self.fit, refinement=replace(self.fit.refinement, events=events))
        self.assertAlmostEqual(patch.residual_l2_after, np.linalg.norm(residual(self.block, after)[sl]), places=10)
        self.assertLess(patch.residual_l2_after, patch.residual_l2_before)
        raw = self.block.raw.copy()
        raw[:sl.start] += 500.
        raw[sl.stop:] -= 500.
        self.assertEqual(patch, refit_window(replace(self.block, raw=raw), self.fit, t_start=start, t_stop=stop))

    def test_bundle_parity_hash_and_alternatives(self):
        params = dict(segment_id=1, t_start=244, t_stop=255, min_next_event_id=2**53+1)
        patch = refit_window(self.root, **params)
        self.assertEqual(patch, refit_window(str(self.root), **params))
        self.assertEqual(patch, refit_window(self.bundle, current_events=self.pair[::-1], **params))
        self.assertEqual(torch.get_num_threads(), 1)
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            self.assertEqual(os.environ[name], '1')
        data = asdict(patch)
        self.assertTrue(data.pop('refit_id'))
        digest = data.pop('patch_sha256')
        self.assertEqual(set(data), {'replaced_event_ids', 'new_events', 'alternatives',
                                     'residual_l2_before', 'residual_l2_after'})
        body = dict(data, segment_id=1, t_start=244, t_stop=255)
        expected = sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self.assertEqual(digest, expected)
        self.assertEqual(patch_digest(1, 244, 255, dict(data, refit_id='ignored')), expected)
        self.assertEqual(patch.replaced_event_ids, sorted(e['event_id'] for e in self.pair))
        ids = {e['event_id'] for e in patch.new_events}
        self.assertEqual(len(ids), 2)
        self.assertGreater(min(ids), params['min_next_event_id'])
        self.assertEqual([e['sample_index'] for e in patch.new_events], [248, 251])
        winner = min(patch.alternatives, key=lambda a: a['score'])
        self.assertEqual(set(winner['seed_ids']), ids)
        self.assertEqual(winner['loss_delta'], 0.)
        self.assertTrue(any(not a['seed_ids'] for a in patch.alternatives))
        for j, trial in enumerate(patch.alternatives):
            self.assertEqual(trial['alt_idx'], j)
            self.assertTrue(trial['replayable'])
            self.assertEqual([e['event_id'] for e in trial['events']], trial['seed_ids'])

    def test_neighbor_center_outside_bounded_window_and_current_override(self):
        # Both event centers precede the bounded interval, but their tails still contribute.
        start, stop = 266, 269
        sl = slice(start-self.margin, stop+self.margin)
        prediction, error = reconstruct_voltage(self.root, 1, sl.start, sl.stop)
        self.assertGreater(np.linalg.norm(prediction), 0.)
        patch = refit_window(self.bundle, segment_id=1, t_start=start, t_stop=stop)
        self.assertEqual(patch.replaced_event_ids, [])
        self.assertEqual(patch.new_events, [])
        self.assertEqual(patch.residual_l2_before, np.linalg.norm(error))
        self.assertEqual(patch.residual_l2_after, patch.residual_l2_before)
        empty = refit_window(self.bundle, segment_id=1, t_start=start, t_stop=stop, current_events=[])
        self.assertAlmostEqual(empty.residual_l2_before, np.linalg.norm(prediction+error), places=11)

    def test_pins_forbidden_active_units_and_component_isolation(self):
        left, right = self.pair
        pin = dict(event_id=left['event_id'], unit_idx=left['unit_idx'])
        params = dict(segment_id=1, t_start=70, t_stop=270, component_id=left['component_id'])
        pinned = refit_window(self.bundle, pinned_events=[pin], **params)
        self.assertEqual(pinned, refit_window(self.bundle, active_unit_ids=[right['unit_idx']], **params))
        self.assertEqual(pinned.replaced_event_ids, [right['event_id']])
        event, = pinned.new_events
        self.assertEqual(event['unit_idx'], right['unit_idx'])
        self.assertGreater(event['event_id'], max(s['event_id'] for s in self.bundle.sources))
        banned = refit_window(self.bundle, pinned_events=[pin], forbidden_event_ids=[right['event_id']], **params)
        self.assertEqual(banned.replaced_event_ids, [right['event_id']])
        self.assertEqual(banned.new_events, [])
        self.assertGreater(banned.residual_l2_after, banned.residual_l2_before)
        with self.assertRaisesRegex(ValueError, 'pinned.*forbidden'):
            refit_window(self.bundle, pinned_events=[pin], forbidden_event_ids=[left['event_id']], **params)

    def test_current_assignment_preserves_physical_template(self):
        left, right = self.pair
        split = dict(left, unit_idx=37)
        patch = refit_window(self.bundle, segment_id=1, t_start=244, t_stop=255,
                             current_events=[right, split], active_unit_ids=[37])
        self.assertEqual(patch.replaced_event_ids, [left['event_id']])
        event, = patch.new_events
        self.assertEqual(event['unit_idx'], 37)
        self.assertEqual(event['template_version_idx'], left['template_version_idx'])

    def test_rescue_fits_offset_and_amplitude_from_override(self):
        # Supply noiseless voltage, a new active ID, and omit the right event from current state.
        prediction, _ = reconstruct_voltage(self.root, 1, 0, len(self.block.raw))
        override = replace(self.block, raw=prediction)
        left = dict(self.pair[0], event_id=10001)
        right = self.pair[1]
        hint = dict(sample_index=251, unit_idx=right['unit_idx'], channel_hint=3)
        patch = refit_window(self.bundle, block_override=override, segment_id=1, current_events=[left],
                             active_unit_ids=[right['unit_idx']], rescue_hints=[hint], t_start=245, t_stop=255)
        self.assertEqual(patch.replaced_event_ids, [])
        event, = patch.new_events
        self.assertGreater(event['event_id'], left['event_id'])
        self.assertEqual(event['sample_index'], 251)
        self.assertEqual(event['template_version_idx'], right['template_version_idx'])
        self.assertAlmostEqual(event['fractional_offset'], right['fractional_offset'], places=5)
        self.assertAlmostEqual(event['amplitude_rel'], right['amplitude_rel'], places=5)
        self.assertLess(patch.residual_l2_after, 1e-4)
        self.assertGreater(patch.residual_l2_before, 1.)

    def test_rescue_must_materialize_even_at_segment_edges(self):
        for tick in (0, len(self.block.raw)-1):
            with self.subTest(tick=tick):
                hint = dict(sample_index=tick, unit_idx=1, channel_hint=None)
                patch = refit_window(self.block, self.fit, t_start=tick, t_stop=tick+1, rescue_hints=[hint])
                event, = patch.new_events
                self.assertEqual(event['sample_index'], tick)
                self.assertTrue(-.5 <= event['fractional_offset'] < .5)
                self.assertTrue(.25 <= event['amplitude_rel'] <= 4.)
                self.assertTrue(np.isfinite(patch.residual_l2_after))

    def test_window_limit_and_invalid_params(self):
        # A non-integral number of ticks per 200 ms rounds down.
        slow = replace(self.block, clock=replace(self.block.clock, rate_hz=1004.))
        patch = refit_window(slow, self.fit, current_events=[], t_start=0, t_stop=200)
        self.assertEqual(patch.residual_l2_before, np.linalg.norm(slow.raw[:200+self.margin]))
        with self.assertRaisesRegex(ValueError, '200 ms'):
            refit_window(slow, self.fit, current_events=[], t_start=0, t_stop=201)
        for options in (dict(t_start=-1), dict(t_start=255), dict(t_stop=240), dict(t_stop=449),
                        dict(t_start=244.), dict(t_stop=True), dict(segment_id=-1), dict(segment_id=2**32),
                        dict(segment_id=2), dict(component_id=0), dict(active_unit_ids=[1234]),
                        dict(pinned_events=[dict(event_id=self.pair[0]['event_id'], unit_idx=1)]),
                        dict(current_events=[self.pair[0], self.pair[0]]), dict(min_next_event_id=-1),
                        dict(rescue_hints=[dict(sample_index=255, unit_idx=1)]),
                        dict(rescue_hints=[dict(sample_index=243, unit_idx=1)]),
                        dict(rescue_hints=[dict(sample_index=250, unit_idx=1, channel_hint=4)])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                refit_window(self.bundle, **dict(dict(segment_id=1, t_start=244, t_stop=255), **options))
