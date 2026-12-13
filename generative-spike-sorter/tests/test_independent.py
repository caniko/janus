import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Comparator(unittest.TestCase):
    def test_duplicates_unmatched_and_fractional_tolerance(self):
        from scripts.independent_eval import hard
        ref = {'a':[2.25,8.5],'b':[7.3]}
        pred = {'x':[7.4],'y':[2.25,2.25,8.25],'z':[32.]}
        row = hard(ref,pred,.25)
        self.assertEqual(row['mapping'],{'a':'y','b':'x'})
        self.assertEqual((row['tp'],row['fp'],row['fn']),(3,2,0))
        self.assertEqual(row['unmatched'],['z'])
        self.assertEqual(hard(ref,pred,.249)['fn'],1)
        self.assertIsNone(hard({}, {}, .1)['micro_f1'])
