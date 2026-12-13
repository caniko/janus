import hashlib
from importlib.util import find_spec
import json
import sys
import unittest
import numpy as np

if find_spec('torch'):
    import torch
    from gensort.inference.motion import design,fit_relative,spline,translation
    from gensort.objective import Noise


def trial(kind):
    rng = np.random.default_rng(53971)
    t = np.linspace(0,2,4001)
    curve = spline(t,np.arange(0,2.1,.5))
    field = np.zeros((len(t),4,3))
    pulses = np.exp(-.5*((np.arange(len(t))%40-20)/2.)**2)
    field[:,:,2] = pulses[:,None]*np.array([.7,.3,-.4,-.8])
    fixed = pulses[:,None]*np.array([12.,-7.,2.,-3.])
    motion = 3*t if kind!='stationary' else np.zeros_like(t)
    y = fixed+motion[:,None]*field[:,:,2]+rng.normal(size=fixed.shape)
    obj = Noise(np.eye(4),np.zeros((4,0)),np.eye(4)).condition(np.ones_like(y,bool))
    modes = translation(4,'xz' if kind=='ambiguous' else 'z')
    result = fit_relative(obj,y,fixed,curve,modes,field,bounds_um=[10.]*modes.shape[-1],velocity=.01)
    relative = result.pop('relative_displacement_um')
    assert np.all(relative[0]==0) and np.all(relative[:,:,:2]==0)
    if kind=='moving':
        result['rmse_um'] = float(np.sqrt(np.mean((relative[:,:,2]-motion[:,None])**2)))
    return result | dict(max_um=float(abs(relative).max()),sha256=hashlib.sha256(relative.tobytes()).hexdigest())


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Rigid(unittest.TestCase):
    def test_allowed_axes_and_rank(self):
        self.assertLess(trial('moving')['rmse_um'],.3)
        self.assertEqual(trial('stationary')['max_um'],0.)
        a = trial('ambiguous')
        self.assertEqual(a['status'],'nonidentifiable')
        self.assertGreater(min(a['prior_eigenvalues']),0.)
        self.assertEqual(a['max_um'],0.)
        with self.assertRaises(ValueError):
            spline([0.,.1,.3],[0.,.3])

    def test_derivative_at_knots(self):
        t = np.linspace(0,1,65)
        curve = spline(t,[0.,.5,1.])
        g = np.random.default_rng(62).normal(size=(65,2,3))
        matrix = torch.from_numpy(design(curve,translation(2,'z'),g))
        x = torch.linspace(-1.,1.,len(matrix),requires_grad=True,dtype=torch.float64)
        loss = .5*torch.einsum('k,ktc->tc',x,matrix).square().sum()
        grad, = torch.autograd.grad(loss,x,create_graph=True)
        hv, = torch.autograd.grad(grad.sum(),x)
        def independent(v):
            return .5*np.sum(((curve.basis @ v)[:,None]*g[:,:,2])**2)
        a = x.detach().numpy()
        for h in (1e-2,1e-3,1e-4):
            self.assertAlmostEqual(float(grad.detach().sum()),(independent(a+h)-independent(a-h))/(2*h),places=7)
            self.assertAlmostEqual(float(hv.sum()),(independent(a+h)+independent(a-h)-2*independent(a))/h**2,places=4)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = {k:trial(k) for k in ('moving','stationary','ambiguous')}
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(results,allow_nan=False))
