import unittest
from importlib.util import find_spec
import numpy as np

from gensort.contracts import Block, Clock, Unit, Event
if find_spec('torch'):
    from gensort.inference.refine import refine
    import torch
    from gensort.model import fit_coefficients, render
    from gensort.objective import Noise


def example(y):
    clock = Clock('s','adc',len(y),1.,20000.)
    b = Block(clock,0,('a','b'),('g','g'),y,np.ones_like(y,bool),(1.,1.),(0.,0.))
    units, coeffs, events = [], [], []
    for i,peak in enumerate((50,51)):
        units.append(Unit(unit_id=str(i),template_version='v',baseline_amplitude_uv=20.,
                          reference_grid_id='r',baseline_status='declared_reference',calibration_record_id='c',
                          support_channel_ids=b.channel_ids,group_ids=('g',)))
        wave = np.zeros((7,2))
        wave[3,i] = 1.
        coeffs.append(fit_coefficients(wave))
        events.append(Event(event_id=str(i),segment_id='s',clock_id='adc',unit_id=str(i),template_version='v',
                            sample_index=peak,fractional_offset=0.,time_seconds=clock.seconds(peak),
                            amplitude_rel=1.,status='provisional'))
    return b, Noise(np.eye(2),np.zeros((2,4)),np.array([[1.,.3],[.3,1.]])), units, coeffs, events


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class RefinementTests(unittest.TestCase):
    def test_voltage_alias_requires_both_joint_alternatives_and_preserves_neighbor(self):
        from dataclasses import replace
        from gensort.inference.transient import contrasts
        b,_,units,c,events = example(np.zeros((100,2)))
        events[1] = replace(events[1],sample_index=50,time_seconds=b.clock.seconds(50))
        events.append(replace(events[0],event_id='neighbor',sample_index=63,time_seconds=b.clock.seconds(63)))
        noise = Noise(contrasts(2),np.zeros((1,4)),np.eye(1))
        b.raw[63,0] = 20.
        # Equal pulses on both contacts: identical voltage for pickup vs synchrony.
        b.raw[50] = 20.
        for backend in ('quadratic','autograd'):
            fit = refine(b,noise,units,c,events,backend=backend,shared_transient=True)
            self.assertEqual([e.event_id for e in fit.events],['neighbor'])
            flag, = fit.trace[0]['flags']
            self.assertEqual(flag['kind'],'ambiguous_shared_transient')
            null,pair = flag['alternatives']
            self.assertEqual((null['kind'],null['ids']),('shared_transient',['neighbor']))
            self.assertEqual((pair['kind'],pair['ids']),('synchrony',['0','1','neighbor']))
            self.assertEqual([e['sample_index'] for e in pair['contested']],[50,50])
        # An identifiable isolated spike remains a required hit under common noise.
        b.raw[50,0] += 20.
        fit = refine(b,noise,units,c,events,shared_transient=True)
        self.assertEqual([e.event_id for e in fit.events],['0','neighbor'])
        self.assertNotIn('flags',fit.trace[0])

    def test_simultaneous_and_null(self):
        y = np.zeros((100,2))
        args = example(y)
        self.assertEqual(len(refine(*args).rejected),2)
        y[51] = [22.,17.]
        result = refine(*args)
        self.assertEqual(sorted(e.sample_index for e in result.events),[51,51])
        self.assertLess(result.trace[0]['after'],result.trace[0]['before'])
        for e in result.events:
            e.validate(args[0].clock,args[2][int(e.unit_id)])
        args[0].valid[50] = False
        self.assertEqual(refine(*args).events,tuple(args[-1]))

    def test_budget_and_rejected_move(self):
        y = np.zeros((100,2))
        args = example(y)
        ones = torch.ones(2,dtype=torch.float64)
        y[:] = render(args[0].clock,torch.tensor([50,51]),ones*0,ones,ones*20,
                      torch.from_numpy(np.stack(args[3]))).numpy()
        result = refine(*args,hypotheses=2,iterations=1)
        self.assertTrue(result.trace[0]['truncated'])
        self.assertEqual(result.trace[0]['before'],result.trace[0]['after'])
        self.assertEqual([e.fractional_offset for e in result.events],[0.,0.])

    def test_sparse_joint_alternative_recovers_two_events_inside_a_chain(self):
        from dataclasses import replace
        b,_,units,c,events = example(np.zeros((100,2)))
        # Two real events, three incompatible candidates. Every four-of-five
        # subset must pay for at least two spurious events.
        noise = Noise(np.eye(2),np.zeros((2,4)),np.eye(2))
        b.raw[50,0] = b.raw[51,1] = 7.
        for t in (41,60,70):
            events.append(replace(events[0],event_id=str(t),sample_index=t,time_seconds=b.clock.seconds(t)))
        args = b,noise,units,c,events
        baseline = refine(*args,hypotheses=4)
        self.assertFalse(baseline.events)
        for backend in ('quadratic','autograd'):
            r = refine(*args,hypotheses=4,sparse=True,backend=backend)
            self.assertEqual([e.event_id for e in r.events],['0','1'])
            singles = {a['ids'][0] for a in r.trace[0]['alternatives'] if len(a['ids']) == 1}
            self.assertEqual(singles, {'0', '1'})
            self.assertLess(r.trace[0]['after'],baseline.trace[0]['after'])
            self.assertTrue(r.trace[0]['truncated'])
            self.assertAlmostEqual(r.events[0].amplitude_rel,.35,places=3)

    def _delayed_compound(self):
        from dataclasses import replace
        from gensort.inference import Result
        from gensort.inference.proposal_bank import collision_pairs
        b,noise,units,c,seeds = example(np.zeros((1500,2)))
        b = replace(b,group_ids=('a','b'))
        units = [replace(u,group_ids=b.group_ids) for u in units]
        wave = np.zeros((7,2))
        wave[1,0],wave[3,1] = 25.,18.
        norm = float(np.linalg.norm(wave))
        units.append(replace(units[1],unit_id='mix',template_version='cross-support-1',
                             baseline_amplitude_uv=norm))
        c.append(fit_coefficients(wave/norm))
        def event(i,t):
            return replace(seeds[0],unit_id=units[i].unit_id,template_version=units[i].template_version,
                           event_id=f'{i}@{t}',sample_index=t,time_seconds=b.clock.seconds(t))
        left = Result('ok',units=units[:1],events=[event(0,t) for t in range(10,1490,50)])
        right = Result('ok',units=units[1:],events=[event(2,t) for t in range(40,1490,50)])
        right.events.extend(event(1,t) for t in range(25,1490,50))
        return b,noise,units,c,event,(left,right),collision_pairs(b,[left,right],units,c)

    def test_delayed_compound_competes_with_independent_pair_and_keeps_neighbor(self):
        from gensort.inference.proposal_bank import collision_pairs
        b,noise,units,c,event,(left,right),pairs = self._delayed_compound()
        candidates = [event(i,t) for i,t in [(0,33),(0,48),(1,50),(2,50),(1,65)]]
        b.raw[33,0] = 20.
        for a,beta,expected in [(20.,20.,['0@33','0@48','1@50']),(25.,18.,['0@33','2@50'])]:
            b.raw[48,0],b.raw[50,1] = a,beta
            fit = refine(b,noise,units,c,candidates,hypotheses=4,sparse=True,backend='quadratic',pairs=pairs)
            self.assertEqual(fit.trace[0]['selected'],expected)
            self.assertTrue(fit.trace[0]['truncated'])
        # If the first pulse only occurs with the compound, do not split it.
        left.events = [event(0,t) for t in range(38,1490,50)]
        self.assertFalse(collision_pairs(b,[left,right],units,c))

    def test_local_partner_only_competes_against_the_winning_compound(self):
        from gensort.inference.wideband import _local_partners
        b,noise,units,c,event,discoveries,pairs = self._delayed_compound()
        primary = [event(i,t) for i,t in [(0,33),(0,48),(2,50),(1,65)]]
        b.raw[33,0] = 20.
        for a,beta,expected in [(20.,20.,['0@33','0@48','2@50:local']),(25.,18.,['0@33','2@50'])]:
            b.raw[48,0],b.raw[50,1] = a,beta
            partners = _local_partners(b,discoveries,units,c,noise,primary,pairs)
            extra = partners['2@50']
            for backend in ('quadratic','autograd'):
                options = dict(hypotheses=4,sparse=True,backend=backend,pairs=pairs)
                previous = refine(b,noise,units,c,primary,**options)
                fit = refine(b,noise,units,c,primary+[extra],reserved={extra.event_id:'2@50'},**options)
                row, = fit.trace
                self.assertEqual(row['selected'],expected)
                self.assertEqual([e.unit_id for e in fit.events],['0','0','1'] if a==20. else ['0','mix'])
                self.assertEqual([x['ids'] for x in row['alternatives'][:-1]],
                                 [x['ids'] for x in previous.trace[0]['alternatives']])
                self.assertLessEqual(row['after'],previous.trace[0]['after']+1e-9)
        b.valid[33] = False
        incomplete = refine(b,noise,units,c,primary+[extra],reserved={extra.event_id:'2@50'},**options)
        self.assertEqual(incomplete.events,tuple(primary))
        self.assertEqual(incomplete.rejected,(extra,))

    def test_isolated_remote_gain_rejects_stationary_and_ignores_collisions(self):
        from dataclasses import replace
        from gensort.inference.cross_time import estimate
        b,_,units,c,event,groups,_ = self._delayed_compound()
        y = np.zeros((400000,2))
        b = replace(b,clock=replace(b.clock,length=len(y)),raw=y,valid=np.ones_like(y,bool))
        wave = np.zeros((7,2))
        wave[3] = 20.,10.
        norm = float(np.linalg.norm(wave))
        units[0] = replace(units[0],template_version='cross-support-1',baseline_amplitude_uv=norm)
        c[0] = fit_coefficients(wave/norm)
        pairs = {units[2].key:((units[0].key,-2),(units[1].key,0))}
        times = np.arange(500,399500,2000)
        def pulse(i,t):
            return replace(event(i,50),sample_index=int(t),event_id=f'{i}@{t}',
                           time_seconds=b.clock.seconds(int(t)))
        events = [pulse(0,t) for t in times]
        amplitude = np.linspace(.6,1.4,len(times))
        y[times,0] = 20*amplitude
        y[times,1] = 10*amplitude
        self.assertFalse(estimate(b,groups,units,c,pairs,events)[0])
        y[times,1] *= np.interp(times,[50000,350000],[.5,1.5])
        curves,used = estimate(b,groups,units,c,pairs,events)
        channel,_,g = curves[units[0].key]
        self.assertEqual(channel,1)
        np.testing.assert_allclose(g,np.linspace(.5,1.5,4),atol=.07)
        # A nearby second spike invalidates the whole observation, not just its peak.
        for t in times[:100]+500:
            events.extend((pulse(0,t),pulse(1,t+2)))
            y[t] = 20.,19.
        events.sort(key=lambda e:e.sample_index)
        other,selected = estimate(b,groups,units,c,pairs,events)
        self.assertEqual(used,selected)
        np.testing.assert_array_equal(other[units[0].key][2],g)
        self.assertFalse(estimate(b,groups,units,c,pairs,events[:10])[0])

    def test_temporal_refit_preserves_reserved_beam_and_physical_core(self):
        from dataclasses import replace
        from gensort.inference.cross_time import rescore
        from gensort.inference.transfer import integer_kernel
        b,noise,units,c,event,_,_ = self._delayed_compound()
        wave = np.zeros((7,2))
        wave[3] = 20.,10.
        norm = float(np.linalg.norm(wave))
        units[0] = replace(units[0],template_version='cross-support-1',baseline_amplitude_uv=norm)
        c[0] = fit_coefficients(wave/norm)
        seeds = [event(i,t) for i,t in [(0,48),(2,50),(1,50)]]
        pairs = {units[2].key:((units[0].key,-2),(units[1].key,0))}
        b.raw[48],b.raw[50,1] = [20.,5.],20.
        fit = refine(b,noise,units,c,seeds,hypotheses=4,sparse=True,backend='quadratic',
                     pairs=pairs,reserved={'1@50':'2@50'})
        curves = {units[0].key:(1,[0.,1.],[.5,.5])}
        self.assertIs(rescore(b,noise,units,c,seeds,fit,pairs,curves,{'0@48'}),fit)
        new = rescore(b,noise,units,c,seeds,fit,pairs,curves,set())
        self.assertEqual([a['ids'] for a in new.trace[0]['alternatives']],
                         [a['ids'] for a in fit.trace[0]['alternatives']])
        self.assertEqual(new.trace[0]['selected'],['0@48','1@50'])
        self.assertLess(new.trace[0]['after'],fit.trace[0]['after'])
        self.assertEqual(new.events[0].key,units[-1].key)
        rendered = integer_kernel(units[-1],c[-1])[1:-1]
        np.testing.assert_allclose(rendered[3],[20.,5.])
        self.assertAlmostEqual(np.linalg.norm(rendered),units[-1].baseline_amplitude_uv)
        np.testing.assert_allclose(integer_kernel(units[0],c[0])[4],[20.,10.])

    def test_reserved_partner_cannot_fill_both_slots_at_zero_lag(self):
        b,noise,units,c,event,_,_ = self._delayed_compound()
        anchor,partner = event(2,50),event(1,50)
        b.raw[50,1] = 35.
        pair = ((units[0].key,0),(partner.key,0))
        for backend in ('quadratic','autograd'):
            with self.assertRaisesRegex(ValueError,'delayed source'):
                refine(b,noise,units,c,[anchor,partner],backend=backend,
                       pairs={anchor.key:pair},reserved={partner.event_id:anchor.event_id})

    def test_local_partner_requires_distinct_peaks_and_unoccupied_support(self):
        from gensort.inference.wideband import _local_partners
        b,noise,units,c,event,discoveries,pairs = self._delayed_compound()
        primary = [event(0,48),event(2,50)]
        def reserve(seeds):
            return _local_partners(b,discoveries,units,c,noise,seeds,pairs)
        b.raw[48,0] = 20.
        self.assertFalse(reserve(primary))
        b.raw[50,1] = 20.
        self.assertEqual(reserve(primary)['2@50'].unit_id,'1')
        self.assertFalse(reserve(primary+[event(1,52)]))
        # Both contacts fire at the same time within the allowed lag windows.
        b.raw[:] = 0.
        b.raw[49] = 20.
        self.assertFalse(reserve(primary))

    def test_matched_innovation_uses_same_metric_and_center_as_likelihood(self):
        from gensort.inference.transfer import matched_seeds
        b,_,units,c,_ = example(np.zeros((100,2)))
        noise = Noise(np.array([[1.,-.3],[.2,1.]]),np.array([[.4,-.1],[-.25,.1]]),np.array([[1.,.4],[.4,1.2]]))
        ones = torch.ones(1,dtype=torch.float64)
        b.raw[:] = render(b.clock,torch.tensor([50]),ones*0,ones*1.6,ones*20,
                          torch.from_numpy(np.stack(c[:1]))).numpy()
        b.raw[51,1] += 3.
        event, = matched_seeds(b,units[:1],c[:1],noise=noise)
        self.assertEqual(event.sample_index,50)
        objective = noise.condition(b.valid)
        white = next(objective.whiten(torch.from_numpy(b.raw)))
        atom = render(b.clock,torch.tensor([50]),ones*0,ones,ones*20,torch.from_numpy(np.stack(c[:1])))
        z = next(objective.whiten(atom))
        self.assertAlmostEqual(event.amplitude_rel,float((z*white).sum()/z.square().sum()),places=11)
