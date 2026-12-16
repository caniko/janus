import unittest
from importlib.util import find_spec
from pathlib import Path
import tempfile
import numpy as np


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Marginal(unittest.TestCase):
    def test_weak_follower_on_interleaved_shanks_with_permuted_adc_input(self):
        from gensort.contracts import Block, Clock
        from gensort.inference.dense import dense_core
        from gensort.objective import Noise
        from scripts.dense_profile import fixture

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'synthetic'
            ids, groups, atoms, truth = fixture(path, 2048, 32, 4, 83402, staggered=True, stress=True)
            samples = np.fromfile(path).reshape(-1, len(ids))
        order = np.random.default_rng(42).permutation(len(ids))
        channels = tuple(ids[i] for i in order)
        gain = np.linspace(.5, 2., len(ids))
        offset = np.linspace(-20., 20., len(ids))
        adc = (samples[:, order] - offset) / gain
        block = Block(Clock('s', 'adc', len(adc), 0., 20000.), 0, channels,
                      tuple(groups[k] for k in channels), adc, np.ones_like(adc, bool), tuple(gain), tuple(offset))
        noise = Noise(np.eye(32), np.zeros((32, 0)), np.eye(32)+.0625)
        events, _ = dense_core(block, noise, atoms, 0, len(adc))
        self.assertEqual(len(events), len(truth))
        for event, (unit, at) in zip(events, truth, strict=True):
            self.assertEqual(event.unit_id, unit)
            self.assertLessEqual(abs(event.sample_index + event.fractional_offset - at), 1.)

    def test_floor_is_a_feasible_boundary_not_a_detection_threshold(self):
        from gensort.contracts import Clock,Block,Unit
        from gensort.inference.dense import Atom,dense_core
        from gensort.model import fit_coefficients
        from gensort.objective import Noise
        u = Unit(unit_id='cell',template_version='v',baseline_amplitude_uv=45.,reference_grid_id='physical',
                 baseline_status='declared_reference',calibration_record_id='fixed',support_channel_ids=('a',),group_ids=('g',))
        wave = np.zeros((21,1))
        wave[10] = -1.
        atom = Atom(u,fit_coefficients(wave),np.ones((1,1)))
        y = np.zeros((512,1))
        y[140,0],y[340,0] = -8.5,-5.
        b = Block(Clock('c','adc',512,0.,20000.),0,('a',),('g',),y,np.ones_like(y,bool),(1.,),(0.,))
        n = Noise(np.eye(1),np.zeros((1,0)),np.eye(1))
        rows,trace = dense_core(b,n,[atom],0,len(y))
        self.assertEqual([e.sample_index for e in rows],[140])
        self.assertEqual(rows[0].amplitude_rel,.25)
        self.assertLess(trace[0]['after'],trace[0]['alternatives'][0]['score'])
