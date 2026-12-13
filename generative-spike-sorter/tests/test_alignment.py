import unittest
from importlib.util import find_spec
import numpy as np
from gensort.contracts import Block,Clock
from gensort.inference import discover


@unittest.skipUnless(find_spec('torch') and find_spec('isosplit5'),'native CPU profile required')
class Origin(unittest.TestCase):
    def test_rebound_not_a_second_identity(self):
        rng = np.random.default_rng(12633)
        y = rng.normal(size=(24000,4))
        times = np.arange(120,23900,200)
        y[times,1] -= 29.
        y[times+6,1] += 13.
        b = Block(Clock('x','adc',25000,0.,20000.),50,tuple('abcd'),('g',)*4,y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)
        result = discover(b,align_extrema=True)
        self.assertEqual(len(result.units),1)
        self.assertEqual([e.sample_index for e in result.events],(times+50).tolist())
        self.assertTrue(any(c.get('trigger_index')==176 and c['sample_index']==170 for c in result.candidates))
