import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from gensort.inference.mixing import screen


class Mixing(unittest.TestCase):
    @staticmethod
    def windows():
        rng = np.random.default_rng(900517)
        blocks = []
        for _ in range(3):
            t = np.arange(120)*100.+rng.uniform(-.45,.45,120)
            a = rng.uniform(.7,1.3,120)
            side = rng.choice([-1.,1.],size=120)
            x = np.column_stack((a,a*side))
            y = np.column_stack((6*a,5*a*side))
            blocks.append((t,a,x,y))
        return blocks

    def test_replication_requires_both_windows(self):
        blocks = self.windows()
        report = screen(blocks,15000.)
        self.assertEqual(report['decision'],'repeatable_contrast')
        for row,(_,a,_,y) in zip(report['windows'],blocks):
            self.assertAlmostEqual(row['gain_vs_zero'],.5*np.square(y).sum())
        blocks[-1][-1][:,1] *= -1
        revised = screen(blocks,15000.)
        self.assertEqual(revised['decision'],'not_replicated')
        self.assertEqual(revised['windows'][:2],report['windows'][:2])
        self.assertEqual(revised['windows'][2]['support'],report['windows'][2]['support'])
        self.assertLess(revised['windows'][2]['gain'],0.)

    def test_gain_only_and_missing_support(self):
        blocks = self.windows()
        for _,a,_,y in blocks:
            y[:,1] = 3*a
        self.assertEqual(screen(blocks,15000.)['decision'],'not_replicated')
        blocks[1] = tuple(v[:0] for v in blocks[1])
        self.assertEqual(screen(blocks,15000.)['decision'],'insufficient_support')
        blocks[0][0][10] = np.nan
        with self.assertRaises(ValueError):
            screen(blocks,15000.)

    def test_smooth_response_is_not_a_discrete_step(self):
        windows = self.windows()
        for t,a,x,y in windows:
            theta = np.linspace(-.9,.9,len(t))
            x[:] = a[:,None]*np.column_stack((np.cos(theta),np.sin(theta)))
            y[:,1] = 20*x[:,1]
        self.assertEqual(screen(windows,15000.)['decision'],'repeatable_contrast')
        report = screen(windows,15000.,continuous=True)
        self.assertEqual(report['decision'],'not_replicated')
        for fold in report['windows']:
            self.assertAlmostEqual(fold['gain'],0.)
        for _,a,x,y in windows:
            y[:,1] += 25*a*np.sign(x[:,1])
        self.assertEqual(screen(windows,15000.,continuous=True)['decision'],'repeatable_contrast')

    def test_exact_binary_contrast_also_has_a_continuous_explanation(self):
        result = screen(self.windows(),15000.,continuous=True)
        self.assertEqual(result['decision'],'not_replicated')
        self.assertAlmostEqual(result['windows'][0]['gain'],0.)

    @unittest.skipUnless(find_spec('torch'),'requires torch')
    def test_frozen_calibration_does_not_follow_late_outliers(self):
        from test_refine import example
        from gensort.inference.transfer import matched_seeds
        rng = np.random.default_rng(913007)
        b,noise,units,c,_ = example(rng.normal(size=(2000,2)))
        late = replace(b,raw=b.raw.copy(),clock=replace(b.clock,segment_id='late'))
        late.raw[100,0] = 21.
        late.raw[300:] *= 20.
        def centers(calibration):
            return [e.sample_index for e in matched_seeds(late,units[:1],c[:1],noise=noise,
                                                          calibration=calibration)]
        self.assertNotIn(100,centers(None))
        self.assertIn(100,centers(b))
        with self.assertRaises(ValueError):
            centers(replace(b,channel_ids=b.channel_ids[::-1]))
