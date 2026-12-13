import unittest
from importlib.util import find_spec
import numpy as np

from gensort.contracts import Block, Clock, Unit, Event
if find_spec('torch'):
    from gensort.inference.refine import refine
    import torch
    from gensort.model import fit_coefficients, render
    from gensort.objective import Noise


def example(y):
    clock = Clock('s','adc',len(y),1.,20000.)
    b = Block(clock,0,('a','b'),('g','g'),y,np.ones_like(y,bool),(1.,1.),(0.,0.))
    units, coeffs, events = [], [], []
    for i,peak in enumerate((50,51)):
        units.append(Unit(unit_id=str(i),template_version='v',baseline_amplitude_uv=20.,
                          reference_grid_id='r',baseline_status='declared_reference',calibration_record_id='c',
                          support_channel_ids=b.channel_ids,group_ids=('g',)))
        wave = np.zeros((7,2))
        wave[3,i] = 1.
        coeffs.append(fit_coefficients(wave))
        events.append(Event(event_id=str(i),segment_id='s',clock_id='adc',unit_id=str(i),template_version='v',
                            sample_index=peak,fractional_offset=0.,time_seconds=clock.seconds(peak),
                            amplitude_rel=1.,status='provisional'))
    return b, Noise(np.eye(2),np.zeros((2,4)),np.array([[1.,.3],[.3,1.]])), units, coeffs, events


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class RefinementTests(unittest.TestCase):
    def test_simultaneous_and_null(self):
        y = np.zeros((100,2))
        args = example(y)
        self.assertEqual(len(refine(*args).rejected),2)
        y[51] = [22.,17.]
        result = refine(*args)
        self.assertEqual(sorted(e.sample_index for e in result.events),[51,51])
        self.assertLess(result.trace[0]['after'],result.trace[0]['before'])
        for e in result.events:
            e.validate(args[0].clock,args[2][int(e.unit_id)])
        args[0].valid[50] = False
        self.assertEqual(refine(*args).events,tuple(args[-1]))

    def test_budget_and_rejected_move(self):
        y = np.zeros((100,2))
        args = example(y)
        ones = torch.ones(2,dtype=torch.float64)
        y[:] = render(args[0].clock,torch.tensor([50,51]),ones*0,ones,ones*20,
                      torch.from_numpy(np.stack(args[3]))).numpy()
        result = refine(*args,hypotheses=2,iterations=1)
        self.assertTrue(result.trace[0]['truncated'])
        self.assertEqual(result.trace[0]['before'],result.trace[0]['after'])
        self.assertEqual([e.fractional_offset for e in result.events],[0.,0.])
