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

    def test_long_chain_unsorted_subsets_and_ar_tails(self):
        from dataclasses import replace
        import torch
        from test_refine import example
        from gensort.model import render
        from gensort.objective import Noise
        from gensort.inference.quadratic import compile_component
        rng = np.random.default_rng(4113)
        b,_,units,c,seeds = example(rng.normal(size=(257,2)))
        # A coincident pair, a one-sample tail overlap, then disjoint supports.
        times = [70,30,30,42,50,71,91,112,113,125,143,150,170,181,200]
        events = [replace(seeds[i%2],sample_index=t,event_id=str(i),
                          time_seconds=b.clock.seconds(t)) for i,t in enumerate(times)]
        noise = Noise(np.array([[1.,.2],[-.1,1.]]),rng.normal(0,.04,(2,8)),
                      np.array([[1.,.3],[.3,1.]]))
        bank = {u.key:(u,x) for u,x in zip(units,c)}
        obj = noise.condition(b.valid)
        y = torch.from_numpy(b.raw)
        compiled = compile_component(events,bank,{},noise,next(obj.whiten(y)),0,obj.normalization)
        for ix in (list(range(len(times))),[8,1,13,0,2,4,5]):
            fn = compiled(ix,12.)
            for shift in (-1.5,0.,1.499):
                xy = np.column_stack((np.array(times)[ix]+shift*(-1.)**np.arange(len(ix)),
                                      rng.uniform(.25,4.,len(ix))))
                x = torch.from_numpy(xy.ravel()).requires_grad_()
                centers = torch.floor(x[::2]+.5).long()
                pred = render(b.clock,centers,x[::2]-centers,x[1::2],torch.full_like(x[::2],20.),
                              torch.from_numpy(np.stack([c[i%2] for i in ix])))
                expected = obj.loss(y,pred)+12*len(ix)
                value,grad = fn(x.detach().numpy())
                self.assertAlmostEqual(value,expected.item(),places=8)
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
