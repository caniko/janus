import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from gensort.contracts import Block, Clock, Event, Unit


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class ContestedFootprints(unittest.TestCase):
    def run_case(self, *, repeated=True, rivals=2, overlap=False, gain_only=False):
        from gensort.inference.footprint import split_footprints
        from gensort.inference.refine import Refinement
        from gensort.inference.wideband import residual

        clock = Clock('s', 'adc', 16000, 0., 15000.)
        y = np.random.default_rng(312).normal(0., .05, (14000, 6))
        b = Block(clock, 1000, tuple('abcdef'), ('x','x','y','y','z','z'), y,
                  np.ones_like(y, bool), (1.,)*6, (0.,)*6)
        units = [Unit(unit_id=name, template_version='cross-support-1',
                      baseline_amplitude_uv=20.+i, reference_grid_id='r', baseline_status='estimated',
                      calibration_record_id=name, support_channel_ids=b.channel_ids,
                      group_ids=('x','y','z')) for i, name in enumerate('abc')]
        discoveries = [SimpleNamespace(units=[u], diagnostics=[]) for u in units]
        coeff = [np.eye(11, 6, i-5) for i in range(3)]

        def event(t, unit):
            return Event(unit_id=unit, template_version='cross-support-1', event_id=f'{unit}:{t}',
                         segment_id='s', clock_id='adc', sample_index=t, fractional_offset=0.,
                         time_seconds=clock.seconds(t), amplitude_rel=1., status='provisional')

        # Same central voltage and contact, different flanks. No refractory
        # conflicts in the parent and no gain cue in the two-shape case.
        events, rejected, minority = [], [], []
        for i, t in enumerate(range(1200, 13200, 100)):
            second = i%4 == 0 if repeated else i < 30
            if second:
                minority.append(t)
            y[t-b.start, 0] -= 20.
            y[t-b.start+(3 if second and not gain_only else -3), 0] += 18.
            if gain_only and second:
                y[t-b.start-4:t-b.start+5] *= .4
            events.append(event(t, 'a'))
            if overlap and second:
                events.append(event(t, 'b'))
            else:
                rejected.extend(event(t, name) for name in 'bc'[:rivals])
        # One rival wins near a rejected seed with strong majority shape.
        # The second wins at a center with no corresponding waveform.
        y[12500, 0], y[12497, 0] = -20., 18.
        for t in (13500, 13700):
            events.append(event(t+1, 'b'))
            rejected.append(event(t, 'a'))
        before = Refinement(tuple(events), tuple(rejected), ())
        def fit(r):
            return SimpleNamespace(units=units, coefficients=coeff, refinement=r)
        expected = residual(b, fit(before))
        after = split_footprints(b, discoveries, units, coeff, before, waveform=True)
        np.testing.assert_array_equal(expected, residual(b, fit(after)))
        self.assertEqual([e.event_id for e in events], [e.event_id for e in after.events])
        self.assertEqual(len(units), len({u.key for u in units}))
        return {e.sample_index:e.unit_id for e in after.events if e.event_id.startswith('a:')}, minority, after.events[-2:]

    def test_sparse_temporal_modes_and_alternate_origin_preserve_fitted_voltage(self):
        ids, minority, (strong, weak) = self.run_case()
        self.assertEqual({t for t, uid in ids.items() if uid != ids[1300]}, set(minority))
        self.assertEqual(strong.unit_id, ids[1300])
        self.assertEqual(weak.unit_id, 'b')

    def test_no_split_from_gain_drift_coincidence_or_single_rival(self):
        for opts in (dict(gain_only=True), dict(repeated=False), dict(overlap=True), dict(rivals=1)):
            with self.subTest(**opts):
                ids, _, (strong, _) = self.run_case(**opts)
                self.assertEqual(set(ids.values()), {'a'})
                self.assertEqual(strong.unit_id, 'b')
