import unittest
from importlib.util import find_spec
import numpy as np
from gensort.contracts import Block,Clock


@unittest.skipUnless(find_spec('torch') and find_spec('isosplit5'),'native CPU profile required')
class Wideband(unittest.TestCase):
    def test_broad_proposals_need_replicated_departure_from_shared_pulse(self):
        from types import SimpleNamespace
        from gensort.inference.proposal_bank import broad_candidates
        from gensort.inference.transfer import _broad_match

        ticks = np.arange(6000, 9000, 250)
        rng = np.random.default_rng(413)
        raw = rng.normal(size=(10000, 8))
        raw[ticks] -= [24., 12., 13., 11., 9., 7., 8., 10.]
        block = Block(Clock('s', 'adc', len(raw), 0., 15000.), 0, tuple('abcdefgh'),
                      ('a',)*4+('b',)*4, raw, np.ones_like(raw, bool), (1.,)*8, (0.,)*8)
        trials = [dict(sample_index=t, signed_z=-8., cluster=0, status='unassigned') for t in ticks]
        core = SimpleNamespace(candidates=trials, diagnostics=[
            dict(label=0, decision='unstable_or_null', gain=300., penalty=200.)])
        groups = [core, SimpleNamespace(diagnostics=[])]
        self.assertFalse(list(broad_candidates(block, groups, 15)))
        # A second contact pattern in one time half is insufficient.
        raw[ticks[:6]+3, 5:] += 16.
        self.assertFalse(list(broad_candidates(block, groups, 15)))
        raw[ticks[6:]+3, 5:] += 16.
        (candidate,) = broad_candidates(block, groups, 15)
        np.testing.assert_array_equal(candidate[-2], ticks)
        wave = candidate[-1]
        self.assertTrue(_broad_match(block, np.zeros(8), ticks[0], wave))
        raw[3000-15:3000+16] = wave.mean(axis=1, keepdims=True)
        self.assertFalse(_broad_match(block, np.zeros(8), 3000, wave))

    def test_spatial_modes_must_resolve_refractory_conflicts(self):
        from types import SimpleNamespace
        from gensort.inference.footprint import _partition
        rng = np.random.default_rng(4137)
        for lag in (8, 60):  # overlapping distinct sources vs a 3 ms burst
            y = rng.normal(size=(40000,8))
            t = np.arange(100,39000,200)
            for i,peak in enumerate((0,4)):
                y[(t+i*lag)[:,None]+np.arange(-1,2),peak] -= rng.uniform(5.,9.,(len(t),1))
            b = Block(Clock('s','adc',len(y),0.,20000.),0,tuple('abcdefgh'),('a',)*4+('b',)*4,
                      y,np.ones_like(y,bool),(1.,)*8,(0.,)*8)
            events = [SimpleNamespace(sample_index=int(j),fractional_offset=0.) for j in np.sort(np.r_[t,t+lag])]
            split = _partition(b,events)
            if lag==60:
                self.assertIsNone(split)
            else:
                labels, audit = split
                self.assertGreater(audit['separated_sub_ms'],.95*len(t))
                self.assertGreater(np.mean(labels[::2]!=labels[1::2]),.95)

    def test_equal_contacts_share_only_acquisition_windows(self):
        from gensort.inference import discover,cluster
        rng = np.random.default_rng(21637)
        y = rng.normal(size=(32000,4))
        y[100:31900:200,:2] -= 18.
        b = Block(Clock('s','adc',32000,0.,32000.),0,tuple('abcd'),('g',)*4,y,np.ones_like(y,bool),(1.,)*4,(0.,)*4)
        r = discover(b)
        self.assertEqual(len(r.units),1)
        self.assertEqual(len(r.events),159)
        self.assertEqual(sum(c['status']=='coincident_trigger' for c in r.candidates),159)
        # Equal features at distinct times are still unidentifiable, not jittered apart.
        features = rng.normal(size=(40,4))
        features[-1] = features[0]
        self.assertEqual(cluster(features,list(range(40)))['reason'],'duplicate_scores')

    def test_multigroup_and_filter_boundary(self):
        from gensort.inference.wideband import spike_band,sort_ring,residual
        rng = np.random.default_rng(37631)
        y = rng.normal(size=(32000,8))
        y[1000:31000:320,0] -= 60.
        y[1000:31000:320,5] -= 60.
        b = Block(Clock('s','adc',34000,2.,32000.),2000,tuple('abcdefgh'),('a',)*4+('b',)*4,
                  y,np.ones_like(y,bool),(1.,)*8,(0.,)*8)
        z = spike_band(b)
        self.assertEqual(z.clock.seconds(z.start),b.clock.seconds(2320))
        f = sort_ring(z)
        self.assertEqual(f.noise.covariance.shape,(8,8))
        self.assertEqual(len({e.unit_id for e in f.refinement.events}),2)
        self.assertLess(np.linalg.norm(residual(z,f)),np.linalg.norm(z.raw))
        b.valid[12000] = False
        with self.assertRaises(ValueError):
            spike_band(b)

    def test_cross_support_requires_reproduction_and_preserves_core_scale(self):
        from gensort.inference.wideband import sort_ring
        from gensort.inference.transfer import integer_kernel
        y = np.random.default_rng(43307).normal(size=(48000,8))
        t = np.arange(200,len(y)-200,320)
        y[t,3] -= 28.
        y[t,4] -= 8.
        y[t[:60],6] += 12.  # no second-half support
        b = Block(Clock('s','adc',50000,2.,20000.),2000,tuple('abcdefgh'),('a',)*4+('b',)*4,
                  y,np.ones_like(y,bool),(1.,)*8,(0.,)*8)
        fit = sort_ring(b,neighborhood='overlap',innovation=True,sparse=True)
        unit = fit.units[0]
        self.assertEqual(unit.template_version,'cross-support-1')
        physical = integer_kernel(unit,fit.coefficients[0])[1:-1]
        core = fit.discoveries[0]
        expected = integer_kernel(core.units[0],core.coefficients[0])[1:-1]
        np.testing.assert_allclose(physical[:,:4],expected,atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(physical),unit.baseline_amplitude_uv)
        self.assertGreater(abs(physical[:,4]).max(),5.)
        self.assertFalse(physical[:,6].any())
        self.assertEqual(unit.support_channel_ids,b.channel_ids)
        self.assertEqual(unit.group_ids,('a','b'))
        self.assertGreater(len(fit.refinement.events),140)
        b.valid[3,1] = False
        with self.assertRaises(ValueError):
            sort_ring(b,neighborhood='overlap')

    def test_overlap_keeps_one_origin_without_claiming_identity(self):
        from gensort.inference.wideband import sort_ring
        y = np.random.default_rng(814091).normal(size=(48000,12))
        t = np.arange(200,len(y)-200,320)
        y[t,3] -= 29.
        y[t,4] -= 22.
        # A third footprint has some synchronous events and independent support.
        other = t.copy()
        other[np.arange(len(t))%4!=0] += 100
        y[other,10] -= 30.
        b = Block(Clock('s','adc',len(y),0.,20000.),0,tuple(map(str,range(12))),
                  ('a',)*4+('b',)*4+('c',)*4,y,np.ones_like(y,bool),(1.,)*12,(0.,)*12)
        fit = sort_ring(b,neighborhood='overlap',innovation=True,sparse=True)
        self.assertTrue(all(d.events for d in fit.discoveries))
        aliases = [a for d in fit.discoveries for a in d.diagnostics if a.get('kind')=='shared_proposal_origin']
        self.assertEqual([a['identity'] for a in aliases],['unresolved'])
        active = {e.unit_id for e in fit.refinement.events}
        self.assertNotIn(aliases[0]['parent'],active)
        self.assertIn(aliases[0]['representative'],active)
        self.assertTrue(active.intersection(e.unit_id for e in fit.discoveries[2].events))
