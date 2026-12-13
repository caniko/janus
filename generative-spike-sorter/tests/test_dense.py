from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Dense(unittest.TestCase):
    def test_support(self):
        from gensort.inference.dense import neighbors
        p = {'a':[0.,0.,0.],'b':[0.,0.,1.],'c':[0.,0.,2.]}
        s = dict(a='s',b='other',c='s')
        self.assertEqual(neighbors(p,s,'a',radius_um=2.,max_contacts=3),('a','c'))
        p['a'][0] = np.nan
        with self.assertRaises(ValueError):
            neighbors(p,s,'a',radius_um=2.,max_contacts=3)

    def test_duration_and_support(self):
        from scripts.dense_profile import measure
        short,_,a = measure(4096,32,1,8191)
        long,_,b = measure(8192,32,1,8191)
        self.assertTrue(short['correct_ids'] and long['correct_ids'])
        self.assertLess(long['max_timing_error'],.2)
        self.assertLessEqual(long['peak_frames'],2432)
        self.assertEqual(a,b[:len(a)])

    def test_interleaved_shanks_with_shuffled_input(self):
        from scripts.dense_profile import measure
        natural,_,a = measure(2048,32,4,34781)
        shuffled,_,b = measure(2048,32,4,34781,permuted=True)
        self.assertTrue(natural['correct_ids'] and shuffled['correct_ids'])
        self.assertEqual(len(a),4)
        np.testing.assert_allclose([t for _,t in a],[t for _,t in b],atol=1e-6,rtol=0.)
