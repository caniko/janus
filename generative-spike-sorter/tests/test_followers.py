import unittest
from importlib.util import find_spec

import numpy as np

from gensort.contracts import Block, Clock, Event, Unit


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class Followers(unittest.TestCase):
    def trial(self, *, reverse=False, early_only=False, attenuate=True):
        from gensort.inference.followers import extend
        from gensort.inference.refine import Refinement
        from gensort.inference.wideband import Ring
        from gensort.model import fit_coefficients
        from gensort.objective import Noise

        rng = np.random.default_rng(9541)
        y = rng.normal(size=(48000, 8))
        start = 2050
        clock = Clock('seg', 'adc', start+len(y), 3., 20000.)
        block = Block(clock, start, tuple('abcdefgh'), ('a',)*4+('b',)*4, y, np.ones_like(y, bool),
                      (1.,)*8, (0.,)*8)
        unit = Unit(unit_id='cell', template_version='v', baseline_amplitude_uv=40.,
                    reference_grid_id='r', baseline_status='estimated', calibration_record_id='c',
                    support_channel_ids=block.channel_ids, group_ids=('a', 'b'))
        noise = Noise(np.eye(8), np.zeros((8, 4)), np.eye(8))
        wave = np.zeros((41, 8))
        wave[18:23, :3] = np.outer([.1, -.4, -1., -.6, .2], [1., .6, .4])
        first = np.arange(1000, len(y), 2000)
        second = first+100
        for at, gain in ((first, 40.), (second, 29. if attenuate else 48.),
                         (second+160, 12.), (second+490, 12.)):
            if early_only and gain == 12.:
                at = at[at < len(y)//2]
            y[at[:, None]+np.arange(-20, 21)] += gain*wave
        if reverse:
            y[(first-160)[:, None]+np.arange(-20, 21)] += 12.*wave
        # Already explained by another fit: never add this one a second time.
        indices = np.sort(np.r_[first, second, second[0]+160]) + start
        events = tuple(Event(event_id=str(i), segment_id='seg', clock_id='adc', unit_id='cell',
                             template_version='v', sample_index=int(i), fractional_offset=0.,
                             time_seconds=clock.seconds(int(i)), amplitude_rel=1., status='provisional')
                       for i in indices)
        fit = Ring((), noise, len(y), (unit,), (fit_coefficients(wave),), events, Refinement(events, (), ()))
        after, _ = extend(block, fit)
        extras = [e for e in after.refinement.events if e not in events]
        for e in extras:
            e.validate(clock, next(u for u in after.units if u.key == e.key))
        self.assertTrue(set(events).issubset(after.refinement.events))
        return [e.sample_index for e in extras], (second[1:]+start+160).tolist()

    def test_isolated_followers_do_not_recruit_recursively_or_move_prior_events(self):
        found, expected = self.trial()
        self.assertEqual(found, expected)

    def test_double_peaked_followers_cannot_supply_missing_support(self):
        from gensort.inference.followers import _screen

        x = np.zeros((20000, 4))
        first = np.arange(500, len(x), 1250)
        pairs = np.column_stack((first, first+75))
        shape = np.array([.2, .5, .75, .9, 1., .9, .75, .5, .2])
        for at, gain in zip(pairs.T, (20., 16.)):
            x[at[:, None]+np.arange(-4, 5), 0] = gain*shape
        # Seven followers per half, each with a weaker crest two samples early.
        centers = np.delete(first+225, [0, 8])
        shape[2:4] = [.88, .76]
        x[centers[:, None]+np.arange(-4, 5), 0] = 6.8*shape
        counts = [set()]
        result = _screen(x, pairs, pairs.ravel(), 15000., 51, (0,), counts)
        self.assertEqual(counts[0], set(centers))
        self.assertIsNone(result)

    def test_reject_symmetric_one_sided_and_non_attenuating_histories(self):
        for kwargs in (dict(reverse=True), dict(early_only=True), dict(attenuate=False)):
            with self.subTest(**kwargs):
                self.assertEqual(self.trial(**kwargs)[0], [])
