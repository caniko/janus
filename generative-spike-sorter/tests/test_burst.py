from dataclasses import asdict
import json
import sys
import unittest
import numpy as np

from gensort.inference.burst import history, proposals


def controls():
    rng = np.random.default_rng(20261)
    a = np.arange(500,20500,1000)
    b = a+80+rng.integers(-2,3,len(a))
    trains = dict(a=a,b=b,c=b+20,d=a,e=a+80)
    w = rng.normal(size=(21,4))
    waves = dict(a=w,b=.6*w,c=w+.2*rng.normal(size=w.shape),d=-w,e=w)
    groups = {k:'one' for k in trains}
    groups['e'] = 'two'
    valid = np.ones(21000,bool)
    valid[520:530] = False
    pairs, dropped = proposals(trains,waves,groups,valid,20000.,limit=2)
    return [dict(p,merged=asdict(p['merged'])) for p in pairs],dropped


class Bursts(unittest.TestCase):
    def test_histories_and_controls(self):
        pairs, dropped = controls()
        self.assertEqual(dropped,0)
        self.assertEqual({(p['lead'],p['follow']) for p in pairs},{('a','b'),('a','c')})
        for p in pairs:
            h = p['merged']['members']
            self.assertEqual(len(h),40)
            self.assertIsNone(h[1][-1])
            self.assertTrue(3.<h[3][-1]<6.)
            self.assertEqual(p['status'],'unresolved')

    def test_collision_and_budget(self):
        y = np.arange(500,12500,1000)
        trains = dict(a=y,b=y,c=y+80)
        valid = np.ones(13000,bool)
        h = history(trains,('a','b'),valid,20000.)
        self.assertEqual(h.collisions,len(y))
        waves = dict.fromkeys(trains,np.eye(5))
        pairs,dropped = proposals(trains,waves,dict.fromkeys(trains,'g'),valid,20000.,limit=1)
        self.assertEqual((pairs[0]['ordered_pair'],dropped),(('a','c'),1))


if __name__ == '__main__':
    result, dropped = controls()
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(dict(proposals=result,dropped=dropped,scope='split followers and coupled distinct both nominated, not accepted; reversed polarity and other group excluded'),allow_nan=False))
