import unittest
from dataclasses import replace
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

    def test_reassigned_winner_cannot_supply_eighth_vote_for_either_group(self):
        from gensort.inference.footprint import _cross_origin, _directions, _resolve_rivals
        from gensort.inference.refine import Refinement

        clock = Clock('s', 'adc', 5000, 0., 15000.)
        y = np.zeros((5000, 4))
        block = Block(clock, 0, tuple('abcd'), tuple('abcd'), y,
                      np.ones_like(y, bool), (1.,)*4, (0.,)*4)
        origins = {k: i for i, k in enumerate('abcd')}
        units = [Unit(unit_id=k, template_version='cross-support-1', baseline_amplitude_uv=20.,
                      reference_grid_id='r', baseline_status='estimated', calibration_record_id=k,
                      support_channel_ids=block.channel_ids, group_ids=block.group_ids) for k in origins]
        events = []
        for i, k in enumerate('a'*16 + 'c'*8 + 'b'*8):
            t = 100*(i+1)
            y[t, 0] = -20.
            events.append(Event(unit_id=k, template_version='cross-support-1', event_id=str(i),
                                segment_id='s', clock_id='adc', sample_index=t, fractional_offset=0.,
                                time_seconds=clock.seconds(t), amplitude_rel=1., status='provisional'))
        means = _directions(block, np.array([100, 200]))
        for source, target in [('b', None), ('b', 'd'), ('d', 'b')]:
            with self.subTest(source=source, target=target):
                last = replace(events[-1], unit_id=source)
                winners = (*events[:-1], last)
                owners = {k: SimpleNamespace(diagnostics=[]) for k in origins}
                versions = {u.key: (u, np.zeros((11, 4))) for u in units}
                assignments, children = {}, []
                if target:
                    seed = replace(last, event_id='rival', unit_id=target)
                    targets = {target: [(target, means, np.array([100]), {})]}
                    _resolve_rivals(block, Refinement(winners, (seed,), ()), targets,
                                    assignments, versions, children)
                    self.assertEqual(assignments[last.event_id].unit_id, target)
                _cross_origin(block, winners, origins, owners, assignments, versions, children, {})
                self.assertEqual(bool(owners['a'].diagnostics), target is None)

    def test_fragmented_winners_require_two_independent_groups(self):
        from gensort.inference.footprint import split_footprints
        from gensort.inference.refine import Refinement
        from gensort.inference.wideband import residual

        clock = Clock('s', 'adc', 6000, 0., 15000.)
        y = np.zeros((5000, 6))
        b = Block(clock, 500, tuple('abcdef'), tuple('xxyyzz'), y,
                  np.ones_like(y, bool), (1.,)*6, (0.,)*6)
        units = [Unit(unit_id=name, template_version='cross-support-1',
                      baseline_amplitude_uv=20.+i, reference_grid_id='r', baseline_status='estimated',
                      calibration_record_id=name, support_channel_ids=b.channel_ids,
                      group_ids=('x','y','z')) for i, name in enumerate('abc')]
        discoveries = [SimpleNamespace(units=[u], diagnostics=[]) for u in units]
        coeff = [np.eye(11, 6, i-5) for i in range(3)]
        events = []
        for i, name in enumerate('a'*16 + 'bc'*8 + 'b'):
            t = 600+100*i
            # A different contact wins the last event. Gain and time origin
            # vary across the other fragments, but the spatial shape repeats.
            y[t-b.start, 4 if i == 32 else 0] = -20. if name == 'a' else -8.
            tick = t + {'a':0, 'b':2, 'c':-2}[name]
            events.append(Event(unit_id=name, template_version='cross-support-1', event_id=str(i),
                                segment_id='s', clock_id='adc', sample_index=tick, fractional_offset=0.,
                                time_seconds=clock.seconds(tick), amplitude_rel=1., status='provisional'))
        # A simultaneous copy cannot supply the eighth independent win.
        duplicate = replace(events[0], unit_id='c', event_id='copy')
        short = Refinement((events[0], duplicate, *events[1:31]), (), ())
        self.assertEqual(split_footprints(b, discoveries, units, coeff, short, waveform=True).events,
                         short.events)
        before = Refinement((events[0], duplicate, *events[1:]), (), ())
        def voltage(result):
            return residual(b, SimpleNamespace(units=units, coefficients=coeff, refinement=result))
        expected = voltage(before)
        after = split_footprints(b, discoveries, units, coeff, before, waveform=True)
        np.testing.assert_array_equal(expected, voltage(after))
        self.assertEqual([e.event_id for e in before.events], [e.event_id for e in after.events])
        target = after.events[0].unit_id
        self.assertEqual(sum(e.unit_id == target for e in after.events), 32)
        self.assertEqual(after.events[1].unit_id, 'c')
        self.assertEqual(after.events[-1].unit_id, 'b')


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class EventCompetition(unittest.TestCase):
    def setUp(self):
        clock = Clock('s', 'adc', 12000, 0., 15000.)
        self.y = np.zeros((12000, 6))
        self.block = Block(clock, 0, tuple('abcdef'), tuple('xxyyzz'), self.y,
                           np.ones_like(self.y, bool), (1.,)*6, (0.,)*6)
        self.bank = [Unit(unit_id=k, template_version='cross-support-1',
                          baseline_amplitude_uv=20., reference_grid_id='r', baseline_status='estimated',
                          calibration_record_id=k, support_channel_ids=self.block.channel_ids,
                          group_ids=('x','y','z')) for k in 'abc']

    def event(self, k, tick):
        return Event(unit_id=k, template_version='cross-support-1', event_id=f'{k}:{tick}',
                     segment_id='s', clock_id='adc', sample_index=tick, fractional_offset=0.,
                     time_seconds=self.block.clock.seconds(tick), amplitude_rel=1., status='provisional')

    def compete(self, events, bank):
        from gensort.inference.footprint import split_footprints
        from gensort.inference.refine import Refinement
        from gensort.inference.wideband import residual

        units = list(bank)
        coeff = [np.eye(11, 6, 'abc'.index(u.unit_id)-5) for u in units]
        discoveries = [SimpleNamespace(units=[u], diagnostics=[]) for u in units]
        ids = [e.event_id for e in events]
        before = Refinement(tuple(events), (), (dict(ids=ids, selected=ids),))
        after = split_footprints(self.block, discoveries, units, coeff, before, waveform=True)
        self.assertEqual(len(units), len({u.key for u in units}))
        def voltage(r):
            return residual(self.block, SimpleNamespace(units=units, coefficients=coeff, refinement=r))
        retained = tuple(e for e in events if e not in after.rejected)
        np.testing.assert_array_equal(voltage(replace(before, events=retained)), voltage(after))
        return after

    def test_only_one_direct_sibling_can_acquire_compatible_events(self):
        from gensort.inference.footprint import _correct_ownership

        anchor, peak = 'a:waveform:0', 'consensus'
        events = [self.event('a', t) for t in range(100, 4900, 100)]
        for i, e in enumerate(events):
            self.y[e.sample_index, int(i == 0)] = -20.
        versions = {self.bank[0].key: (self.bank[0], np.eye(11, 6))}

        def correct(parent, rival=False, second=False):
            rows = list(events)
            if rival:
                rows[2] = replace(rows[2], unit_id='b')
            assigned = {e.event_id: replace(e, unit_id=peak if i%2 else anchor)
                        for i, e in enumerate(rows)}
            peaks = {peak: (anchor, parent)}
            if second:
                peaks['other'] = (anchor, parent)
                assigned[rows[-1].event_id] = replace(rows[-1], unit_id='other')
            _correct_ownership(self.block, rows, assigned, {anchor: ('a', 0)}, peaks, versions, [])
            return [assigned[e.event_id].unit_id for e in rows]

        self.assertEqual(correct('a'), [anchor] + [peak]*47)
        # A foreign winner, a cross-parent consensus or competing branches
        # must not extend a train even with exactly the same voltage.
        for labels in (correct('a', rival=True), correct(None), correct('a', second=True)):
            self.assertEqual(labels[::2], [anchor]*24)

    def test_recurring_shape_not_gain_noise_or_burst_creates_a_child(self):
        for case in ('recurring', 'gain', 'one-off', 'burst', 'two shapes'):
            with self.subTest(case=case):
                self.y.fill(0.)
                events = []
                alternative = {3, 10, 17, 24}
                for i in range(36):
                    t = 100+200*i
                    if case == 'burst' and i in alternative:
                        t = 8000+40*i//7
                    if i in alternative and case == 'gain':
                        self.y[t, :2] = -4.
                    elif i in alternative and (case != 'one-off' or i == 3):
                        self.y[t+3, :2] = -12.
                    elif case == 'two shapes' and i-1 in alternative:
                        self.y[t-3, :2] = -12.
                    else:
                        self.y[t, :2] = -20.
                    events.append(self.event('a', t))
                events.sort(key=lambda e: e.sample_index)
                after = self.compete(events, self.bank[:2])
                self.assertEqual([e.event_id for e in after.events], [e.event_id for e in events])
                changed = {i for i, e in enumerate(after.events) if e.unit_id != 'a'}
                self.assertEqual(changed, alternative if case == 'recurring' else set())

    def test_overlaps_need_isolated_partner_support_and_preserve_both_calls(self):
        for supported in (False, True):
            self.y.fill(0.)
            events = []
            for i in range(40):
                t = 100+200*i
                events.append(self.event('a', t))
                if i in (3, 10, 17, 24):
                    self.y[t+3, :2] = -12.
                elif i in (5, 12, 19):
                    self.y[t+1, 2:4] = -20.
                    self.y[t-3, :2] = -8.
                    events.append(self.event('b', t+1))
                else:
                    self.y[t, :2] = -20.
            if supported:
                for t in range(8500, 9500, 200):
                    events.append(self.event('b', t))
                    self.y[t, 2:4] = -20.
            after = self.compete(events, self.bank[:2])
            self.assertEqual([e.event_id for e in after.events], [e.event_id for e in events])
            self.assertEqual([e.sample_index for e in after.events if e.unit_id == 'a:overlap'],
                             [1100, 2500, 3900] if supported else [])
            self.assertEqual([e for e in after.events if e.unit_id == 'b'],
                             [e for e in events if e.unit_id == 'b'])

    def test_montague_burst_followers_and_collisions_keep_their_owners(self):
        # Montague injection timing on the 15 kHz clock: 3 ms, 0.55 gain
        # followers and a second source about 0.13 ms from the first.
        events = []
        for i, t in enumerate(range(200, 9800, 300)):
            events.append(self.event('a', t))
            self.y[t, :2] = -20.
            if i%2:
                self.y[t+45, :2] = -11.
                events.append(self.event('a', t+45))
            else:
                self.y[t+2, 2:4] = -18.
                events.append(self.event('b', t+2))
        after = self.compete(events, self.bank[:2])
        self.assertEqual(after.events, tuple(events))
        self.assertFalse(after.rejected)

    def test_attenuated_sibling_events_reunite_but_orthogonal_neighbor_does_not(self):
        from gensort.inference.footprint import _cross_origin

        events = [self.event('a', t) for t in range(100, 9700, 100)]
        labels = ['a:waveform:0', 'a:waveform:1', 'a:waveform:2']
        assignments = {}
        for i, e in enumerate(events):
            self.y[e.sample_index, int(i%3 == 2)] = -8. if i%3 == 1 else -20.
            assignments[e.event_id] = replace(e, unit_id=labels[i%3])
        origins = dict.fromkeys(['a', *labels], 0)
        owners = {k: SimpleNamespace(diagnostics=[]) for k in origins}
        versions = {self.bank[0].key: (self.bank[0], np.eye(11, 6))}
        lineage = {k: ('a', 0) for k in labels}
        _cross_origin(self.block, events, origins, owners, assignments, versions, [], lineage)
        result = [assignments[e.event_id].unit_id for e in events]
        self.assertEqual(set(result[::3]), {result[0]})
        self.assertEqual(set(result[1::3]), {result[0]})
        self.assertEqual(set(result[2::3]), {labels[2]})
        self.assertNotEqual(result[0], labels[2])

    def test_sibling_vote_and_relabel_exclude_other_parents_after_rival_move(self):
        from gensort.inference.footprint import _cross_origin, _directions, _resolve_rivals
        from gensort.inference.refine import Refinement

        parent, rival = 's:0:1', 's:0:10'
        unit = replace(self.bank[0], unit_id=parent)
        target = f'{rival}:waveform:0'
        events = [self.event(parent, t) for t in range(100, 3300, 100)]
        for e in events:
            self.y[e.sample_index, 0] = -20.
        seeds = tuple(self.event(rival, e.sample_index) for e in events[-8:])
        means = _directions(self.block, np.array([100, 200]))
        for split, group in ((False, 0), (True, 0), (True, 1)):
            with self.subTest(split=split, rival_group=group):
                assignments, children = {}, []
                lineage = {target: (rival, 0)}
                origins = {parent: 0, rival: group, target: group}
                if split:
                    for i, e in enumerate(events):
                        child = f'{parent}:spatial:{i%2}'
                        lineage[child] = (parent, i%2)
                        origins[child] = 0
                        assignments[e.event_id] = replace(e, unit_id=child)
                owners = {k: SimpleNamespace(diagnostics=[]) for k in origins}
                versions = {unit.key: (unit, np.eye(11, 6))}
                targets = {rival: [(target, means, np.array([5000]), {})]}
                _resolve_rivals(self.block, Refinement(tuple(events), seeds, ()), targets,
                                assignments, versions, children)
                moved = [assignments[e.event_id] for e in events[-8:]]
                self.assertEqual({e.unit_id for e in moved}, {target})
                _cross_origin(self.block, events, origins, owners, assignments, versions, children, lineage)
                self.assertEqual([assignments[e.event_id] for e in events[-8:]], moved)
                own = {assignments.get(e.event_id, e).unit_id for e in events[:-8]}
                self.assertEqual(len(own), 1)
                self.assertEqual(own == {parent}, not split)
                self.assertNotIn(target, own)

    def test_competing_anchors_follow_the_flank_not_group_order(self):
        # Both templates peak at the same contact. Every origin wins both.
        events = []
        for i, t in enumerate(range(100, 9700, 100)):
            self.y[t, 0] = -20.
            self.y[t+(3 if i%2 else -3), 0] = 18.
            events.append(self.event('abc'[i%3], t))
        for bank in (self.bank, self.bank[::-1]):
            result = [e.unit_id for e in self.compete(events, bank).events]
            self.assertEqual(len(result), len(events))
            self.assertEqual(set(result[::2]), {result[0]})
            self.assertEqual(set(result[1::2]), {result[1]})
            self.assertNotEqual(result[0], result[1])

    def test_duplicate_loses_but_attenuated_second_spike_pays_for_itself(self):
        events = []
        for i, t in enumerate(range(100, 2100, 100)):
            self.y[t, i%2] = -20.
            events.append(self.event('ab'[i%2], t))
        for t in (2200, 2400):
            self.y[t, 0] = -20.
            events.extend((self.event('a', t), self.event('b', t+2)))
        # The stronger pulse accounts for > 80% of *both* windows.
        self.y[2402, 1] = -7.
        after = self.compete(events, self.bank[:2])
        self.assertEqual(after.rejected, (events[-3],))
        self.assertEqual(after.events[-3:], (events[-4], *events[-2:]))
        self.assertEqual(after.trace[0]['duplicates'], {'b:2202': 'a:2200'})
        self.assertEqual(after.trace[0]['selected'], [e.event_id for e in after.events])

    def test_distinct_supported_neighbor_is_not_an_alias_at_the_gain_floor(self):
        events = []
        for i, t in enumerate(range(100, 2100, 100)):
            self.y[t, i%2] = -20.
            if i%2:
                self.y[t-2, 0] = -4.
            events.append(self.event('ab'[i%2], t))
        # A weak second source contributes voltage on both contacts.
        # Scaling it up to 0.25 would cost more than omitting it.
        self.y[2200, 0], self.y[2202, 1] = -20.4, -2.
        events.extend((self.event('a', 2200), self.event('b', 2202)))
        after = self.compete(events, self.bank[:2])
        self.assertEqual(after.events, tuple(events))
        self.assertFalse(after.rejected)
