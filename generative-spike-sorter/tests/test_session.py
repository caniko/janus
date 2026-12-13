from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from gensort.contracts import Block,Clock,Unit
if find_spec('torch'):
    import torch
    from gensort.inference.session import registry,session
    from gensort.model import fit_coefficients
    from gensort.objective import Noise


class Segment:
    def __init__(self):
        self.clock = Clock('local','adc',4100,2.,20000.)
        self.times = np.array([202.,511.75,512.25,768.,1024.,1535.8,2010.,2600.,3072.,3320.,3750.])
        self.x = np.random.default_rng(9127).normal(size=(4100,2))
        self.units,self.c = [],[]
        self.peak = 0
        for k in range(2):
            nodes = np.exp(-.5*(np.arange(-10,11)/1.6)**2)[:,None]*np.eye(2)[k]
            self.units.append(Unit(unit_id=str(k),template_version='v',baseline_amplitude_uv=30.*np.linalg.norm(nodes),
                                   reference_grid_id='r',baseline_status='declared_reference',calibration_record_id='c',
                                   support_channel_ids=('a','b'),group_ids=('g',)))
            self.c.append(fit_coefficients(nodes/np.linalg.norm(nodes)))
            for t in self.times[k::2]:
                self.x[:,k] += 30*np.exp(-.5*((np.arange(4100)-t)/1.6)**2)
        self.digest = sha256(self.x.tobytes()).hexdigest()

    def read(self,s,a,b,channels):
        assert s=='local' and 0<=a<b<=4100
        self.peak = max(self.peak,b-a)
        valid = np.ones((b-a,2),bool)
        valid[max(0,2300-a):max(0,2310-a)] = False
        return Block(self.clock,a,channels,('g','g'),self.x[a:b],valid,(1.,1.),(0.,0.))

    def fit(self,path,core=512,origin=0,**options):
        noise = Noise(np.eye(2),np.zeros((2,0)),np.eye(2))
        return list(session(self,self.clock,self.units,self.c,noise,path,source_sha256=self.digest,core=core,origin=origin,**options))


def measure():
    s = Segment()
    hashes = []
    with tempfile.TemporaryDirectory() as root:
        for size,start in [(512,0),(768,0),(1024,137),(613,511)]:
            cores = s.fit(Path(root)/str(size),size,start)
            rows = [e for c in cores for e in c['events']]
            assert all(c['key']['start']<=e['sample_index']+e['fractional_offset']<c['key']['stop'] for c in cores for e in c['events'])
            assert sum(c['invalid_frames'] for c in cores)==10
            assert len(set(e['event_id'] for e in rows))==len(s.times)==len(rows)
            errors = abs(np.array([e['sample_index']+e['fractional_offset'] for e in rows])-s.times)
            assert max(errors)<2.
            hashes.append(dict(core=size,origin=start,sha256=sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                               max_error_samples=float(max(errors)),events=len(rows)))
    return dict(schedules=hashes,peak_read=s.peak,exact=len({x['sha256'] for x in hashes})==1)


@unittest.skipUnless(find_spec('torch'),'requires torch')
class Session(unittest.TestCase):
    def test_schedules(self):
        result = measure()
        self.assertTrue(result['exact'])
        self.assertLessEqual(result['peak_read'],1024+384)

    def test_resume_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'fit'
            s = Segment()
            part = s.fit(path,limit=2)
            self.assertFalse((path/'complete.json').exists())
            with self.assertRaises(ValueError):
                s.fit(path,core=256,resume=True)
            s.x[50,0] += 1
            with self.assertRaises(ValueError):
                s.fit(path,resume=True)
            s = Segment()
            full = s.fit(path,resume=True)
            self.assertEqual(full[:2],part)
            self.assertEqual(full,s.fit(path,resume=True))
            self.assertTrue((path/'complete.json').exists())
            p = sorted(path.glob('core-*.json'))[0]
            p.write_bytes(p.read_bytes().replace(b'accepted_core',b'changed'))
            with self.assertRaises(ValueError):
                s.fit(path,resume=True)

    def test_registry(self):
        s = Segment()
        a,b = s.units
        old = list(zip(s.units,s.c))
        new = replace(a,template_version='v2')
        gain = {(a.key,new.key):10.,(b.key,new.key):20.}
        def status(previous,continuous):
            return registry(previous,[(new,s.c[0])],continuous=continuous,gain_nats=gain)[new.key]['status']
        self.assertEqual(status(old,True),'continued')
        self.assertEqual(status(old,False),'identity_unresolved')
        self.assertEqual(status([(a,s.c[0]),(b,s.c[0])],True),'identity_unresolved')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(measure(),allow_nan=False))
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
