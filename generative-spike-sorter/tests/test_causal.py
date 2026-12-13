from importlib.util import find_spec
import unittest
import numpy as np
from gensort.contracts import Clock,Block,Unit


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Causality(unittest.TestCase):
    def setUp(self):
        self.clock = Clock('seg','adc',128,1.,20000.)
        self.unit = Unit(unit_id='a',template_version='v',baseline_amplitude_uv=30.,
                         reference_grid_id='physical',baseline_status='declared_reference',
                         calibration_record_id='fixed',support_channel_ids=('c',),group_ids=('g',))
        self.c = np.zeros((21,1))
        self.c[10] = -1.
        self.y = np.zeros((128,1))
        self.y[[12,43,112]] = -20.

    def stream(self):
        from gensort.inference.causal import CausalFilter
        return CausalFilter(self.clock,self.unit,self.c,projected_sd_uv=1.)

    def packet(self,start,stop):
        y = self.y[start:stop]
        return Block(self.clock,start,('c',),('g',),y,np.ones_like(y,bool),(1.,),(0.,))

    def test_prefix_and_delivery_bound(self):
        single = self.stream()
        result = [(i,e) for i in range(128) for e in single.push(self.packet(i,i+1))]
        self.assertEqual([(i,e.sample_index) for i,e in result],[(24,12),(55,43),(124,112)])
        self.y[56:] = 1000.
        batched = self.stream()
        prefix = batched.push(self.packet(0,32))+batched.push(self.packet(32,64))
        self.assertEqual(prefix[:2],[e for _,e in result[:2]])
        self.assertTrue(all(e.status=='provisional' for e in prefix))

    def test_packet_loss_resets_history(self):
        s = self.stream()
        self.assertEqual(s.push(self.packet(0,24)),[])
        invalid = self.packet(24,30)
        invalid.valid[0] = False
        with self.assertRaises(ValueError):
            s.push(invalid)
        self.assertEqual(s.push(self.packet(30,54)),[])
        self.assertEqual(s.dropped_frames,6)
        with self.assertRaises(ValueError):
            s.push(self.packet(53,60))
        self.assertEqual([e.sample_index for e in s.push(self.packet(54,56))],[43])
        with self.assertRaises(ValueError):
            s.push(self.packet(56,90))
