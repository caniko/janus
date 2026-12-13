import json
from importlib.util import find_spec
import sys
import unittest
import numpy as np
from scipy.signal import lfilter,find_peaks
from gensort.contracts import Block,Clock
if find_spec('torch'):
    import torch
    from gensort.inference.neighborhood import neighborhoods,compare
    from gensort.objective import fit_noise


def case(mode, seed):
    rng = np.random.default_rng(seed)
    n = 9000
    groups = ('a',)*4+('b',)*4
    def generate(sid):
        y = lfilter([1.],[1.,-.3],rng.normal(size=(n,8))+.3*rng.normal(size=(n,1)),axis=0)
        witness = rng.normal(size=(n,2))
        grid = np.arange(-8,9)
        wave = np.exp(-.5*(grid/1.6)**2)[:,None]
        foot = np.array([10.,-7.,3.,1.,-9.,2.,6.,-4.])
        if mode=='common':
            foot[:] = 9.
        for j,t in enumerate(range(150,8800,250)):
            # Witness electrodes are never in the eight fitted or scored channels.
            if mode=='overlap':
                y[t-8:t+9,:4] += wave*foot[:4]
                y[t-5:t+12,4:] += wave*foot[4:]
                witness[t,0] += 20
                witness[t+3,1] += 20
            else:
                y[t-8:t+9] += wave*foot
                if mode=='synchronous':
                    y[t-8:t+9,4:] += rng.uniform(-.6,.6)*wave*foot[4:]
                witness[t] += 20
                if mode=='shared':
                    witness[t,j%2] -= 20
        times = {key:find_peaks(witness[:,k],height=8,distance=30)[0] for k,key in enumerate(('a','b'))}
        b = Block(Clock(sid,'adc',n,0.,20000.),0,tuple(map(str,range(8))),groups,y,np.ones_like(y,bool),(1.,)*8,(0.,)*8)
        return b,times
    train,trains = generate('train')
    held,test = generate('held')
    clean = np.ones(n,bool)
    pred = {}
    for k,t in trains.items():
        index = t[:,None]+np.arange(-16,17)
        clean[index] = False
        z = np.zeros_like(train.raw)
        z[index] = train.raw[index].mean(axis=0)
        z[:,np.array(groups)!=k] = 0.
        pred[k] = z
    noise, count = fit_noise(train.voltage(),train.valid,clean)
    proposal, = neighborhoods(train,trains,pred,clean)
    result = compare(train,held,noise,proposal,trains,test)
    from gensort.inference.topology import joint_fit
    state,audit = joint_fit(train,held,noise,trains,test,dict(a='a',b='b'),clean)
    assert tuple(train.group_ids)==groups and all(trains[k].tolist()==v for k,v in result['rollback'].items())
    return dict(result=result,proposal=proposal,training_rows=count,joint=audit,partition=state.partition)


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Joint(unittest.TestCase):
    def test_decisions(self):
        for i,k in enumerate(('shared','synchronous','common','overlap')):
            with self.subTest(case=k):
                run = case(k,62143+i)
                self.assertEqual(len(run['partition']),1 if k=='shared' else 2)
                r = run['result']
                self.assertEqual(r['decision']=='shared_candidate',k=='shared')
                if k=='overlap':
                    self.assertGreater(r['collisions'],0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = {k:case(k,62143+i) for i,k in enumerate(('shared','synchronous','common','overlap'))}
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(results,allow_nan=False))
