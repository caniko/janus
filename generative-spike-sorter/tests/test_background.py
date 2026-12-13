from hashlib import sha256
from importlib.util import find_spec
import json
import sys
import unittest
import numpy as np
from scipy.stats import multivariate_t

from gensort.contracts import Block, Clock
if find_spec('torch'):
    import torch
    from gensort.inference.background import background,student_loss
    from gensort.objective import Noise


def control():
    n = 5000
    t = np.arange(n)
    slow = 5*np.sin(t*2*np.pi/n)[:,None]+[2.,-3.]
    raw = slow+np.random.default_rng(411).normal(size=(n,2))
    b = Block(Clock('0','adc',n,0.,20000.),0,('a','b'),('g','g'),raw,np.ones_like(raw,bool),(1.,1.),(0.,0.))
    noise = Noise(np.eye(2),np.zeros((2,0)),np.eye(2))
    clean = np.ones(n,bool)
    clean[2400:2600] = False
    before = background(b,noise,clean).numpy()
    raw[2500,0] -= 3.
    after = background(b,noise,clean).numpy()
    dc = background(b,noise,clean,slow=False).numpy()
    unmasked = background(b,noise,np.ones(n,bool)).numpy()
    return dict(slow_rmse=float(np.sqrt(np.mean((slow-after)**2))),dc_rmse=float(np.sqrt(np.mean((slow-dc)**2))),
                change_uv=float(abs(before-after).max()), unmasked_error_uv=float(abs(unmasked[2500,0]-slow[2500,0])),
                background_sha256=sha256(after.tobytes()).hexdigest())


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Background(unittest.TestCase):
    def test_leakage(self):
        result = control()
        self.assertEqual(result['change_uv'],0.)
        self.assertLess(result['unmasked_error_uv'],.15)
        self.assertLess(result['slow_rmse'],result['dc_rmse'])

    def test_student_normalization(self):
        x = np.random.default_rng(18).standard_t(5,(40,2))
        c = np.array([[2.,.8],[.8,1.]])
        x[20:,1] = np.nan
        obj = Noise(np.eye(2),np.zeros((2,0)),c).condition(np.isfinite(x))
        loss = student_loss(obj,torch.from_numpy(x),torch.zeros_like(torch.from_numpy(x)))
        nll = -multivariate_t.logpdf(x[8:20],shape=c,df=5).sum()-multivariate_t.logpdf(x[28:,0],shape=2.,df=5).sum()
        self.assertAlmostEqual(float(loss),nll)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = control()
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(result,allow_nan=False))
