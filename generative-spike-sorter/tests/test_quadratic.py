from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec('torch'),'requires torch')
class CompiledLikelihood(unittest.TestCase):
    def test_unequal_ar_coupled_contacts_and_cubic_joins(self):
        import torch
        from test_refine import example
        from gensort.model import render
        from gensort.objective import Noise
        from gensort.inference.quadratic import compile_component
        b,_,units,c,events = example(np.random.default_rng(7629).normal(size=(100,2)))
        bank = {u.key:(u,x) for u,x in zip(units,c)}
        noise = Noise(np.array([[1.,-.3],[.2,1.]]),np.array([[.4,-.1],[-.25,.1]]),np.array([[1.,.4],[.4,1.2]]))
        obj = noise.condition(b.valid)
        y = torch.from_numpy(b.raw)
        compiled = compile_component(events,bank,{},noise,next(obj.whiten(y)),0,obj.normalization)
        for subset in ([0,1],[1]):
            fn = compiled(subset,12.)
            for shift in (-1.5,-1.,-.5,-.015,0.,.5,1.,1.499):
                x = torch.tensor([[50.+shift,.25],[51.-shift,2.4]],dtype=torch.float64)[subset].flatten().requires_grad_()
                t = x[::2]
                centers = torch.floor(t+.5).long()
                pred = render(b.clock,centers,t-centers,x[1::2],torch.full_like(t,20.),torch.from_numpy(np.stack(c)[subset]))
                expected = obj.loss(y,pred)+12*len(subset)
                value,grad = fn(x.detach().numpy())
                self.assertAlmostEqual(value,expected.item(),places=9)
                np.testing.assert_allclose(grad,torch.autograd.grad(expected,x)[0].numpy(),atol=1e-9,rtol=1e-11)

    def test_rejection_and_mask_match_oracle(self):
        from test_refine import example
        from gensort.inference.refine import refine
        args = example(np.zeros((100,2)))
        args[0].raw[51,0] = 22.
        for masked in (False,True):
            args[0].valid[51] = not masked
            a = refine(*args)
            b = refine(*args,backend='quadratic')
            self.assertEqual([(e.key,e.sample_index) for e in a.events],[(e.key,e.sample_index) for e in b.events])
            self.assertEqual(len(b.rejected),0 if masked else 1)
            if not masked:
                self.assertAlmostEqual(a.trace[0]['after'],b.trace[0]['after'],places=9)
