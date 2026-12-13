from dataclasses import replace
from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Topology(unittest.TestCase):
    def test_shifted_origins_and_simultaneous_distinct(self):
        from test_refine import example
        from gensort.inference.transfer import matched_seeds
        from gensort.model import fit_coefficients
        y = np.zeros((100,2))
        y[51] = [22.,17.]
        block,_,units,c,_ = example(y)
        shifted = np.zeros((7,2))
        shifted[0,0] = 1.
        rows = matched_seeds(block,units+[replace(units[0],unit_id='shifted')],c+[fit_coefficients(shifted)])
        self.assertEqual(len(rows),2)
        self.assertIn(('1',51),[(e.unit_id,e.sample_index) for e in rows])
        self.assertTrue(any((e.unit_id,e.sample_index) in [('0',51),('shifted',54)] for e in rows))

    def test_reassign_burst_leader_and_preserve_inputs(self):
        from scripts.joint_benchmark import segment
        from gensort.inference.topology import joint_fit
        from gensort.objective import fit_noise
        rng = np.random.default_rng(59131)
        train,trains = segment(rng,'burst','adaptation')
        dev,witness = segment(rng,'burst','validation')
        before = {k:v.copy() for k,v in trains.items()}
        clean = np.ones(len(train.raw),bool)
        for times in trains.values():
            clean[times[:,None]+np.arange(-32,33)] = False
        noise,_ = fit_noise(train.voltage(),train.valid,clean)
        state,audit = joint_fit(train,dev,noise,trains,witness,dict.fromkeys(trains,'local'),clean,
                                half=12,initial=(('a','c'),('b',)))
        self.assertEqual(state.partition,(('a','b'),('c',)))
        self.assertTrue(any(t['action']=='reassign' for t in audit['trace']))
        self.assertLess(state.held,audit['trace'][0]['validation_nll'])
        for k,v in before.items():
            np.testing.assert_array_equal(v,trains[k])
