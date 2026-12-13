"""Independent repeat voltage at a common calibrated relative state, not new-animal validation."""
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import torch
from gensort.inference.mechanics import deformation
from gensort.inference.motion import fit_relative,spline,translation
from gensort.objective import Noise


def compare(y,repeat,fixed,g,curve,config):
    n = len(y)
    pos = np.zeros((4,3))
    pos[:,2] = np.arange(4)*20
    shape = np.zeros((4,3,1))
    shape[:,0,0] = [1.,-1.,-1.,1.]
    flex,k = deformation(pos,('a',)*4,[(i,i+1,1.) for i in range(3)],shape)
    rigid = translation(4,'z')
    objective = Noise(np.eye(4),np.zeros((4,0)),np.eye(4)).condition(np.ones_like(y,bool))
    base = float(objective.loss(torch.from_numpy(repeat),torch.from_numpy(fixed)))
    alternatives = {}
    for name,modes,weights in [('rigid',rigid,[0.]),('flex',np.concatenate((rigid,flex),axis=2),config['stiffness_per_s_um2'])]:
        rows = []
        estimates = []
        for v,w,f in itertools.product(config['velocity_s_um2'],weights,config['template_flexibility']):
            confounds = curve.basis.T[:,:,None]*fixed if f=='profile_gain' else ()
            fit = fit_relative(objective,y,fixed,curve,modes,g,bounds_um=[8.]*modes.shape[-1],velocity=v,
                               stiffness=np.diag([0.,w*k.item()]) if w else None,nuisance=confounds)
            delta = fit['relative_displacement_um']
            pred = fixed+np.sum(delta*g,axis=2)
            score = float(objective.loss(torch.from_numpy(repeat),torch.from_numpy(pred)))
            rows.append(dict(velocity=v,stiffness=w,template=f,status=fit['status'],rank=fit['likelihood_rank'],
                             min_singular=min(fit['profiled_singular_values']),gain=base-score,prior=fit['prior_cost']))
            estimates.append(delta)
        center = estimates[len(estimates)//2]
        spread = max(float(abs(x-center).max()) for x in estimates)
        alternatives[name] = dict(rows=rows,spread_um=spread,estimate=center,
                                  stable=spread<=config['max_displacement_change_um'] and
                                  all(r['status']=='supported_local' for r in rows))
    return alternatives


def measure(seed,case,config):
    t = np.linspace(0.,2.,2001)
    curve = spline(t,np.arange(0.,2.1,.5))
    rng = np.random.default_rng(seed)
    p = (1/(1+((np.arange(len(t))%20-10)/1.4)**2))[:,None]
    fixed = p*np.array([17.,-11.,-8.,3.])
    g = np.zeros((len(t),4,3))
    g[:,:,2] = p*np.array([1.,.6,-.9,-1.])
    g[:,:,0] = p*np.array([-.8,1.,1.,-.7])
    u = 4*np.sin(np.pi*t/2)
    d = np.zeros_like(g)
    if case=='flat_tetrode':
        g[:] = 0.
    if case=='waveform_mimic':
        g[:,:,2] = fixed/12
    if case in ('rigid','bend'):
        d[:,:,2] = u[:,None]
    if case=='bend':
        d[:,:,0] = (t*(2-t))[:,None]*[2.,-2.,-2.,2.]
    if case=='step':
        d[t>=1.,:,2] = 4.
    # Small unmodelled quadratic response, no spline sampling by generator.
    expected = fixed+np.sum(g*(d+.002*d**2),axis=2)
    if case=='waveform_mimic':
        expected = fixed*(1+u[:,None]/12)
        np.testing.assert_allclose(expected,fixed+u[:,None]*g[:,:,2])
    y,repeat = expected+rng.normal(size=(2,*expected.shape))
    results = compare(y,repeat,fixed,g,curve,config)
    pick = 'fixed'
    gain = 0.
    for name,r in results.items():
        low = min(row['gain'] for row in r['rows'])
        if r['stable'] and low-gain>=config['minimum_withheld_gain_nats']:
            pick = name
            gain = max(row['gain'] for row in r['rows'])
    # Breaks are supplied acquisition metadata in this negative control.
    if case=='step':
        pick = 'unsupported_break'
    selected = results[pick]['estimate'] if pick in results else np.zeros_like(g)
    for r in results.values():
        del r['estimate']
    record = dict(selected=pick,models=results,sha256=sha256(selected.tobytes()).hexdigest())
    if case in ('rigid','bend') and pick in results:
        record['rmse_um'] = float(np.sqrt(np.mean(np.sum((selected-d)**2,axis=2))))
    return record


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads(Path('configs/motion_competition.json').read_text())
    runs = {str(s):{c:measure(s,c,config) for c in config['cases']} for s in config['seeds']}
    controls = all(all(r[k]['selected']=='fixed' for k in ('flat_tetrode','stationary','waveform_mimic'))
                   and all(x['gain']>=-config['stationary_allowed_loss_nats'] for m in r['stationary']['models'].values() for x in m['rows'])
                   and all(any(x['status']=='nonidentifiable' for x in r[c]['models']['rigid']['rows'])
                           for c in ('flat_tetrode','waveform_mimic')) for r in runs.values())
    qualified = {kind:controls and all(r[case]['selected']==kind and r[case]['rmse_um']<=config['max_identifiable_rmse_um']
                                      for r in runs.values()) for kind,case in [('rigid','rigid'),('flex','bend')]}
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    print(json.dumps(dict(runs=runs,negative_controls=controls,synthetic_support=qualified,production='fixed',
                          scope='Known local fields and event drive. Reject step without a new segment. No measured GIN field.'),allow_nan=False))
