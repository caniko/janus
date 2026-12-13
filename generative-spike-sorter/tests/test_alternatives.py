from importlib.util import find_spec
import json
import sys
import unittest
import numpy as np


def predict():
    from test_session import Segment
    from test_refine import example
    from gensort.inference.transfer import matched_seeds
    from gensort.inference.refine import refine
    from gensort.inference.alternatives import profiles
    from gensort.objective import Noise
    y = np.zeros((100,2))
    y[50,0],y[51,1] = 20.,18.
    b,noise,units,c,seeds = example(y)
    report = profiles(b,noise,{u.key:(u,x) for u,x in zip(units,c)},seeds,noise_status='noise_model_inadequate')
    s = Segment()
    block = s.read('local',0,2250,('a','b'))
    candidates = matched_seeds(block,s.units,s.c)
    result = refine(block,Noise(np.eye(2),np.zeros((2,0)),np.eye(2)),s.units,s.c,candidates)
    return report,s,candidates,result.events


def benchmark():
    report,s,candidates,events = predict()
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    from gensort.reference_scores import draw_bank,evaluate_bank
    # Held-out synthetic measurement, only one neuron observed. Include a
    # possible missed reference event outside the injected train.
    times = (2+np.r_[s.times[:7:2],2120.]/20000).tolist()
    bank,meta = draw_bank([1.,.8,.65,1.,.2],8473)
    meta.update(segment='local',candidate_ids=[f'r{i}' for i in range(len(times))],times_s=times,
                interval_s=[2.,2.+2250/20000],provenance='synthetic uncertain reference A',timing_uncertainty=None,excluded=[])
    def trains(rows):
        return {k:[e.time_seconds for e in rows if e.unit_id==k] for k in sorted({e.unit_id for e in rows})}
    methods = {key:evaluate_bank(times,bank,trains(rows),.0001) for key,rows in [('candidate',candidates),('refined',events)]}
    return dict(alternatives=report,reference=meta,comparison=methods,tolerance_s=.0001,
                paired_mean_delta_f1=float(np.mean(np.array(methods['refined']['draws'])[:,2]-np.array(methods['candidate']['draws'])[:,2])),
                unmatched_reference_rate=1-methods['candidate']['expected'][1],
                scope='One synthetic cell. Mean Jaccard map fixed across draws per method. No population inference or probability calibration.')


class Scores(unittest.TestCase):
    @unittest.skipUnless(find_spec('torch'),'requires torch')
    def test_profile(self):
        report = predict()[0]
        self.assertEqual(len(report['alternatives']),9)
        top = report['alternatives'][0]
        self.assertEqual(top['kind'],'overlap')
        np.testing.assert_allclose([r['amplitude_rel'] for r in top['events']],[1.,.9],atol=.01)
        self.assertEqual(sum(r['kind']=='no_event' for r in report['alternatives']),1)
        self.assertEqual(report['abstentions'][0]['kind'],'unassigned_unit')
        self.assertEqual(report['noise_status'],'noise_model_inadequate')
        self.assertNotIn('probability',report)

    def test_estimands_and_partial_truth(self):
        from gensort.reference_scores import evaluate_bank,draw_bank,calibration
        r = evaluate_bank([.1],np.array([[True],[False]]),{'x':[.1],'y':[.5]},.0001)
        self.assertEqual(r['expected'][2],.5)
        self.assertAlmostEqual(r['of_mean_counts'][2],2/3)
        bank,_ = draw_bank([1.,0.],57)
        hard = evaluate_bank([.1,.2],bank,{'x':[.1,.1],'y':[.5]},.0001,exhaustive=True)
        self.assertEqual(hard['counts_tp_fp_fn'],[[1,2,0]]*1000)
        self.assertEqual(calibration([.25,.75],[0,1])['brier'],.0625)
        with self.assertRaises(ValueError):
            draw_bank([1.3],57)


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(benchmark(),allow_nan=False))
