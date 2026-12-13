"""A second unlabelled unit is not a known false detection in a paired recording."""
from importlib.util import find_spec
import unittest
import sys
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(find_spec('torch') and find_spec('requests'),'research extras required')
class PartialMetrics(unittest.TestCase):
    def test_partial_and_exhaustive_estimands(self):
        with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'scripts'),*sys.path]):
            from real_qualification import metrics
        ref = {'known':[20.,100.,180.]}
        pred = {'a':[21.,100.,330.],'b':[240.,320.]}
        row = metrics(ref,pred,20000.)
        self.assertEqual(row['unmatched'],['b'])
        self.assertAlmostEqual(row['mapped_precision'],2/3)
        self.assertAlmostEqual(row['recall'],2/3)
        self.assertAlmostEqual(row['micro_f1'],.5)
        self.assertEqual(row['median_us'],25.)
        empty = metrics(ref,{},20000.)
        self.assertIsNone(empty['mapped_precision'])
        self.assertEqual(empty['mapped_f1'],0.)
