import json
from importlib.util import find_spec
import sys
import unittest
import numpy as np

from gensort.contracts import Block, Clock
from gensort.inference.burst import history
if find_spec('torch'):
    import torch
    from gensort.inference.waveform import fit_waveforms, normalize
    from gensort.model import fit_coefficients
    from gensort.objective import Noise


def challenge(distinct, *, locked=False, seed=61289, exponential=False):
    rng = np.random.default_rng(seed+int(distinct))
    size = 8200
    valid = np.ones(size,bool)
    t = np.arange(100,8100,400)
    trains = dict(a=t,b=t+80,c=t+82 if locked else t+np.where(np.arange(len(t))%2,82,210))
    h = [history(trains,keys,valid,20000.) for keys in [('a',),('b',),('c',),('a','b')]]
    grid = np.arange(-8,9)
    wave = np.exp(-.5*(grid/1.7)**2)[:,None]*np.array([15.,5.])
    other = np.exp(-.5*(grid/1.2)**2)[:,None]*np.array([1.,-12.])
    init = np.stack([fit_coefficients(.93*z) for z in (wave,wave,other)])
    y = rng.normal(size=(size,2))
    for i in t:
        # A 16 ms interval does not fully reset an 8 ms recovery curve.
        leader = 1.-.35*np.exp(-1.5) if exponential and i!=t[0] else 1.
        y[i-8:i+9] += wave*leader
        y[i+72:i+89] += wave*(np.array([.65,1.55]) if distinct else .65)
    for i in trains['c']:
        y[i-8:i+9] += other
    block = Block(Clock('s','adc',size,0.,20000.),0,('0','1'),('g',)*2,y,np.ones_like(y,bool),(1.,1.),(0.,0.))
    noise = Noise(np.eye(2),np.zeros((2,0)),np.eye(2))
    fits = {}
    for key,indices,burst in [('fixed',[3,2],False),('merged',[3,2],True),('separate',[0,1,2],False)]:
        histories = [h[i] for i in indices]
        fit = fit_waveforms(block,noise,histories,init[[0,2]] if len(indices)==2 else init,burst=burst)
        pred, rel = fit.predict(block.clock,histories)
        fits[key] = dict(version=fit.version,attenuation=fit.attenuation.tolist(), trace=fit.trace,
                         rss=float(np.sum((y-pred.numpy())**2)), median_log=float(np.median(np.log(rel[:len(histories[0].members)]))))
    return fits


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Physiology(unittest.TestCase):
    def test_voltage_gauge(self):
        x = np.random.default_rng(205).normal(size=(2,9,3))
        idx = np.array([0,1,1,0,1])
        gains = np.array([1.,1.,.55,.61,.8])
        shape,b,c = normalize(x,gains,idx)
        np.testing.assert_allclose(shape[idx]*(gains/c[idx]*b[idx])[:,None,None],x[idx]*gains[:,None,None])
        for k in (0,1):
            self.assertAlmostEqual(np.median(np.log(gains[idx==k]/c[k])),0.)

    def test_overlap_with_history_and_coupling(self):
        burst = challenge(False)
        self.assertLess(burst['merged']['rss'],burst['fixed']['rss'])
        steady = .35/(np.exp(-.5)-.65*np.exp(-2))
        self.assertAlmostEqual(burst['merged']['attenuation'][0],steady,delta=.08)
        known = challenge(False,seed=81017,exponential=True)
        self.assertAlmostEqual(known['merged']['attenuation'][0],.35/np.exp(-.5),delta=.08)
        pair = challenge(True)
        self.assertLess(pair['separate']['rss'],pair['merged']['rss'])
        confounded = challenge(False,locked=True,seed=4137)
        self.assertIn(0,confounded['merged']['trace']['unsupported_depth'])
        self.assertEqual(confounded['merged']['attenuation'][0],0.)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = dict(burst_overlap=challenge(False),coupled_distinct_overlap=challenge(True),
                   exponential=challenge(False,seed=81017,exponential=True),
                   original_locked=challenge(False,locked=True,seed=4137),
                   original_distinct_locked=challenge(True,locked=True,seed=4137))
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(results,allow_nan=False))
