import unittest
from importlib.util import find_spec
import numpy as np

from gensort.contracts import Block, Clock
from gensort.inference import cluster, discover
from gensort.inference.native import pca


class Proposals(unittest.TestCase):
    def test_tied_axes_and_inverse(self):
        x = np.vstack([np.eye(10), -np.eye(10)])
        p = pca(x)
        np.testing.assert_allclose(p['basis'], np.eye(10)[:,:8])
        np.testing.assert_allclose(np.cov(p['features'].T), np.eye(8), atol=1e-14)
        np.testing.assert_allclose(p['features'] @ p['factor'].T, x[:,:8])
        self.assertIsNone(pca(np.ones((100, 4))))
        with self.assertRaises(ValueError):
            cluster(np.full((20,4), np.nan), list(range(20)))

    @unittest.skipUnless(find_spec('torch'), 'torch extra required')
    def test_mask_and_coincident_proposals(self):
        raw = np.random.default_rng(42).normal(size=(5000, 4))
        valid = np.ones_like(raw, dtype=bool)
        noise = Block(Clock('x','y',6000,0.,20000.), 100, tuple('abcd'), ('g',)*4, raw, valid, (1.,)*4,(0.,)*4)
        null = discover(noise)
        self.assertEqual((null.units, null.events), ([], []))
        valid[490,0] = False
        raw[500, 1] = -20
        raw[2000,:2] = [-20, 20]
        b = noise
        first = discover(b)
        raw[490,0] = np.nan
        second = discover(b)
        self.assertEqual(first.candidates, second.candidates)
        self.assertEqual(first.status,'low_support')
        self.assertIn((600,'incomplete_support'), [(c['sample_index'],c['status']) for c in first.candidates])
        self.assertEqual([x['channel_id'] for x in first.candidates if x['sample_index']==2100], ['a','b'])
        valid[:] = False
        self.assertEqual(discover(b).status, 'insufficient_support')

    @unittest.skipUnless(find_spec('torch') and find_spec('isosplit5'), 'locked native profile required')
    def test_hidden_dictionary(self):
        rng = np.random.default_rng(807)
        y = rng.normal(size=(50000, 4))
        clock = Clock('seg','adc',len(y),1.,20000.)
        for i,t in enumerate(range(200, 49800, 200)):
            y[t-1:t+2,i%2] += [4.,16.,5.]
        b = Block(clock, 0, tuple('abcd'), ('g',)*4, y, np.ones_like(y,bool), (1.,)*4,(0.,)*4)
        result = discover(b)
        self.assertEqual(len(result.units), 2, result.diagnostics)
        self.assertEqual(len(result.events), 248)
        for u in result.units:
            samples = [e for e in result.events if e.key==u.key]
            self.assertEqual(len({e.sample_index % 400 for e in samples}), 1)
            self.assertAlmostEqual(np.median(np.log([e.amplitude_rel for e in samples])), 0.)
