"""Symmetry controls for calibrated local-field motion experiments."""
from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Symmetry(unittest.TestCase):
    def test_translation_strength_and_label_gauges(self):
        from gensort.inference.motion import design,spline,translation
        contacts = np.array([0.,20.,40.,60.])
        sources = np.array([10.,32.])
        t = np.linspace(0,1,101)
        pulses = np.exp(-((t[:,None]-[.4,.42])/.1)**2)
        curve = spline(t,[0.,.5,1.])
        def field(z,s,amp,w):
            dz = z[None]-s[:,None]
            drive = w*amp
            voltage = drive @ np.exp(-dz**2/400)
            gradient = np.zeros((len(t),4,3))
            gradient[:,:,2] = drive @ (-dz/200*np.exp(-dz**2/400))
            return voltage,design(curve,translation(4,'z'),gradient)
        base = field(contacts,sources,[1.,2.],pulses)
        paired = field(contacts+23,sources[::-1]+23,[4.,.5],pulses[:,::-1]*[.5,2.])
        for a,b in zip(base,paired):
            np.testing.assert_allclose(a,b,atol=1e-14)
            self.assertGreater(np.linalg.norm(a),.01)

    def test_motion_confounded_by_template_gain(self):
        from scripts.motion_competition import measure
        import json
        from pathlib import Path
        config = json.loads((Path(__file__).parents[1]/'configs/motion_competition.json').read_text())
        case = measure(971,'waveform_mimic',config)
        self.assertEqual(case['selected'],'fixed')
        rows = case['models']['rigid']['rows']
        self.assertTrue(any(x['gain']>20 for x in rows))
        self.assertTrue(all(x['rank']==0 for x in rows if x['template']=='profile_gain'))
