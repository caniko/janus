import json
import unittest
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar

from gensort.contracts import Clock

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('torch extra required')
from gensort.model import cubic, fit_coefficients, observed_loss, render


def double(x):
    return torch.as_tensor(x, dtype=torch.float64)


class Splines(unittest.TestCase):
    def test_knots(self):
        x = double([k+d for k in range(-2, 3) for d in (-1.e-7, 0., 1.e-7)]).requires_grad_()
        oracle = BSpline.basis_element(np.arange(-2, 3), extrapolate=False)
        z = cubic(x)
        errors = []
        for order in range(3):
            target = np.nan_to_num(oracle(x.detach().numpy(), nu=order))
            errors.append(float(np.max(abs(z.detach().numpy()-target))))
            self.assertLess(errors[-1], 2e-14)
            if order < 2:
                z, = torch.autograd.grad(z.sum(), x, create_graph=True)
        # The third derivative jumps: cancel the O(h) term at exact knots.
        knots = np.arange(-2., 3.)
        def oracle_second(h):
            values = [np.nan_to_num(oracle(knots + i*h)) for i in (-1, 0, 1)]
            return (values[0]-2*values[1]+values[2])/h**2
        for h in (.01, .001):
            np.testing.assert_allclose(2*oracle_second(h/2)-oracle_second(h),
                                       z.detach().numpy()[1::3], atol=1e-7, rtol=1e-5)
        print('knot errors', errors)

    def test_masked_overlap(self):
        c = Clock('seg', 'lab', 32, 100., 30000.)
        centers = torch.tensor([13, 15])
        coeff = torch.randn((2, 7, 2), generator=torch.Generator().manual_seed(7), dtype=torch.float64)/4
        args = [double([.23, -.31]), double([.7, .9]), double([1.2, .8]), coeff]
        for t in args:
            t.requires_grad_()
        y = render(c, centers, *args)
        isolated = sum(render(c, centers[i:i+1], *(t[i:i+1] for t in args)) for i in range(2))
        torch.testing.assert_close(y, isolated, rtol=0, atol=0)
        torch.testing.assert_close(y, render(c, centers, args[0], args[1]/2, args[2]*2, coeff))
        oracle = BSpline.basis_element(np.arange(-2, 3), extrapolate=False)
        expected = np.zeros(y.shape)
        for i, center in enumerate(centers.tolist()):
            lag = np.arange(32)[:, None] - center - args[0][i].item() - np.arange(-3,4)
            expected += (args[1][i]*args[2][i]).item() * np.nan_to_num(oracle(lag)) @ coeff[i].detach().numpy()
        np.testing.assert_allclose(y.detach().numpy(), expected, atol=1e-14)
        with self.assertRaises(ValueError):
            render(c, torch.tensor([4,15]), *args)
        obs = torch.zeros_like(y)
        mask = torch.ones_like(y, dtype=torch.bool)
        mask[14, 1] = False
        obs[~mask] = float('nan')
        def loss(inputs):
            return observed_loss(obs, render(c, centers, *inputs), mask)
        value = loss(args)
        obs[~mask] = 1.e9
        torch.testing.assert_close(value, loss(args))
        grad = torch.autograd.grad(value, args, create_graph=True)
        curvature = torch.autograd.grad(grad[0][0], args[0])[0][0].item()
        results = {}
        with torch.no_grad():
            for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                errors = []
                for j, t in enumerate(args):
                    direction = torch.zeros_like(t)
                    direction.flatten()[0] = h
                    lo, hi = [loss(args[:j]+[t+sign*direction]+args[j+1:]).item() for sign in (-1,1)]
                    if j == 0:
                        err2 = abs((hi-2*value.item()+lo)/h**2-curvature)
                    if h == 1e-5:
                        np.testing.assert_allclose((hi-lo)/(2*h), grad[j].flatten()[0].item(),
                                                   atol=1.e-7, rtol=1.e-5)
                    errors.append(abs((hi-lo)/(2*h)-grad[j].flatten()[0].item()))
                results[h] = [max(errors), err2]
        print('max gradient and timing curvature errors', json.dumps(results))
        self.assertLess(results[1e-5][0], 1e-7)
        self.assertLess(results[1e-4][1], 1e-7)
        self.assertLess(results[1e-4][1], abs(curvature)*1e-5)

    def test_nodal_conversion(self):
        t = np.arange(-20., 21.)
        nodes = np.exp(-t*t/18.)[:, None]
        coeff = double(fit_coefficients(nodes))[None]
        clock = Clock('b', 'lab', 61, 2., 30000.)
        def predict(d):
            return render(clock, torch.tensor([30]), double([d]), double([1.]), double([1.]), coeff).numpy()[:, 0]
        np.testing.assert_allclose(predict(0)[10:51], nodes[:,0], atol=1e-14)
        # Smooth Gaussian only: bound the error vs. a separately sampled linear oracle.
        for phase in (-.49, -.21, 0., .31, .49):
            linear = np.interp(np.arange(-30, 31)-phase, t, nodes[:,0], left=0, right=0)
            self.assertLess(np.max(abs(predict(phase)-linear)), .015)
            fit = minimize_scalar(lambda d, y=linear: np.linalg.norm(predict(d)-y), bounds=(-.5,.499999), method='bounded')
            self.assertLess(abs(fit.x-phase), .004)
