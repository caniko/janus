import unittest
from importlib.util import find_spec
import numpy as np

if find_spec('torch'):
    import torch
    from gensort.objective import Noise, fit_noise


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class ConditionalTests(unittest.TestCase):
    def test_marginal_gap_prefix_and_gradient(self):
        c = np.array([[4., 1.], [1., 2.]])
        noise = Noise(np.eye(2),np.array([[.4],[-.2]]),c)
        y = torch.arange(64,dtype=torch.float64).reshape(-1,2)
        valid = np.ones(y.shape,bool)
        valid[10:20,1] = False
        valid[20:22] = False
        y[~valid] = np.nan
        p = torch.ones_like(y,requires_grad=True)
        obj = noise.condition(valid)
        self.assertEqual((obj.prefix,obj.scored,obj.empty_frames),(40,10,2))
        expected = 0.
        for t in (8,9,18,19,30,31):
            n = int(valid[t].sum())
            z = y.numpy()-1
            u = z[t,:n]-noise.phi[:n,0]*z[t-1,:n]
            m = c[:n,:n]
            expected += .5*(u @ np.linalg.solve(m,u)+np.linalg.slogdet(m)[1]+n*np.log(2*np.pi))
        loss = obj.loss(y,p)
        self.assertAlmostEqual(float(loss.detach()),expected)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertFalse(p.grad[~valid].any())
        self.assertNotEqual(float(p.grad[7,0]),0.)
        self.assertEqual(float(p.grad[22,0]),0.)
        with self.assertRaises(ValueError):
            noise.condition(valid[:8])

    def test_exclusion_and_reference(self):
        y = np.random.default_rng(42).standard_normal((1000,2))
        y[:,1] = -y[:,0]
        ok = np.ones_like(y,bool)
        clean = np.ones(len(y),bool)
        clean[300:340] = False
        with self.assertRaisesRegex(ValueError,'null space'):
            fit_noise(y,ok,clean)
        a = np.array([[.5,-.5]])
        n, rows = fit_noise(y,ok,clean,coordinates=a)
        self.assertEqual(rows,944)
        y[~clean] = np.nan
        m, _ = fit_noise(y,ok,clean,coordinates=a)
        np.testing.assert_array_equal(m.phi,n.phi)
        np.testing.assert_array_equal(m.covariance,n.covariance)
        ok[20:30,0] = False
        self.assertEqual(n.condition(ok).scored,974)
        with self.assertRaises(ValueError):
            Noise(a,np.array([[.9999]]),np.eye(1))
