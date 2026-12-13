import unittest
from importlib.util import find_spec
import numpy as np

from gensort.contracts import Block,Clock


@unittest.skipUnless(find_spec('torch') and find_spec('isosplit5'),'requires native sorter')
class ProposalBank(unittest.TestCase):
    def test_followers_and_coupled_neighbors(self):
        from gensort.inference import discover
        from gensort.inference.proposal_bank import proposal_bank
        t = np.arange(250,32000-150,400)
        for extra,expected in [(0.,1),(7.,2)]:
            with self.subTest(extra=extra):
                y = np.random.default_rng(7053).normal(size=(32000,4))
                y[t,0] -= 32.
                y[t+60,0] -= 18.
                y[t+60,1] += extra
                block = Block(Clock('s','c',33000,0.,20000.),401,tuple('abcd'),('g',)*4,
                              y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)
                r = discover(block,align_extrema=True)
                selected,trace = proposal_bank(block,r)
                self.assertEqual(len(r.units),2)
                self.assertEqual(len(selected),expected)
                self.assertEqual(trace[0]['counts'],[len(t),0])
                self.assertEqual(trace[0]['held_gain']>0,not extra)

    def test_alias_requires_separate_component_support_and_additivity(self):
        from gensort.inference.proposal_bank import _compound
        a = np.arange(100,30000,250)
        times = dict(u=a,v=a+2,x=a+50,y=a+125)
        x,y = np.zeros((2,21,3))
        x[10,0],y[10,1] = -12.,15.
        z = x+np.roll(y,2,axis=0)
        waves = dict(x=x,y=y,u=z,v=np.roll(z,-2,axis=0))
        def trial():
            return _compound('u','v',set(waves),waves,times,np.ones(3))
        self.assertEqual(trial()['decision'],'use_superposition')
        times['x'] = a-1
        self.assertIsNone(trial())
        times['x'] = a+50
        waves['u'][10,2] = waves['v'][8,2] = 15.
        self.assertEqual(trial()['decision'],'retain')
