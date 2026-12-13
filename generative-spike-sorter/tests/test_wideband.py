import unittest
from importlib.util import find_spec
import numpy as np
from gensort.contracts import Block,Clock


@unittest.skipUnless(find_spec('torch') and find_spec('isosplit5'),'native CPU profile required')
class Wideband(unittest.TestCase):
    def test_equal_contacts_share_only_acquisition_windows(self):
        from gensort.inference import discover,cluster
        rng = np.random.default_rng(21637)
        y = rng.normal(size=(32000,4))
        y[100:31900:200,:2] -= 18.
        b = Block(Clock('s','adc',32000,0.,32000.),0,tuple('abcd'),('g',)*4,y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)
        r = discover(b)
        self.assertEqual(len(r.units),1)
        self.assertEqual(len(r.events),159)
        self.assertEqual(sum(c['status']=='coincident_trigger' for c in r.candidates),159)
        # Equal features at distinct times are still unidentifiable, not jittered apart.
        features = rng.normal(size=(40,4))
        features[-1] = features[0]
        self.assertEqual(cluster(features,list(range(40)))['reason'],'duplicate_scores')

    def test_multigroup_and_filter_boundary(self):
        from gensort.inference.wideband import spike_band,sort_ring,residual
        rng = np.random.default_rng(37631)
        y = rng.normal(size=(32000,8))
        y[1000:31000:320,0] -= 60.
        y[1000:31000:320,5] -= 60.
        b = Block(Clock('s','adc',34000,2.,32000.),2000,tuple('abcdefgh'),('a',)*4+('b',)*4,
                  y,np.ones_like(y,bool),(1.,)*8,(0.,)*8)
        z = spike_band(b)
        self.assertEqual(z.clock.seconds(z.start),b.clock.seconds(2320))
        f = sort_ring(z)
        self.assertEqual(f.noise.covariance.shape,(8,8))
        self.assertEqual(len({e.unit_id for e in f.refinement.events}),2)
        self.assertLess(np.linalg.norm(residual(z,f)),np.linalg.norm(z.raw))
        b.valid[12000] = False
        with self.assertRaises(ValueError):
            spike_band(b)
