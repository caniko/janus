"""Fixed known-bank injected and uninjected pairs. No training on either arm."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.signal import lfilter

from gensort.readers import NCS
from refine_benchmark import challenge


def grid(train,test,scale,*,spike_band=False):
    return {f'ar{p}_{name}':challenge(train,test,scale,order=p,width=w,diagnostics=True,spike_band=spike_band)
            for p in (0,4) for name,w in [('diagonal',1),('block',2),('full',4)]}


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    controls = {}
    for seed in (81483,43913):
        rng = np.random.default_rng(seed)
        y = lfilter([1.],[1.,-.6,.15],rng.normal(size=(24576,4))+.7*rng.normal(size=(24576,1)),axis=0)
        controls[str(seed)] = grid(y[:16384],y[16384:],25.)
    with NCS(sorted(Path('data/gate_a/ncs').glob('CSC*.ncs')),clock_id='gin-574',group_id='CSC') as r:
        train = r.read('0',0,160000,r.channel_ids).voltage()
        gin = {str(t):grid(train,r.read('0',t,t+8192,r.channel_ids).voltage(),200.,spike_band=True)
               for t in (200000,240000)}
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    passed = (all(x['within_point_two_ms']==12 and x['minimum_eigenvalue']>0 and x['monotone']
                  for group in (*controls.values(),*gin.values()) for x in group.values())
              and all(not x['no_injection_retained'] for group in controls.values() for x in group.values())
              and all(g['ar4_full']['screen']['status']=='adequate_development_only' for g in controls.values()))
    print(json.dumps(dict(passed=passed,stationary=controls,gin=gin,
          protocol='Synthetic unchanged. GIN: subtract centered 49-point Hann mean from voltage and templates, discard 24-frame edges. Compare NLL only within transform. Blocks are numerical pairs. Uninjected GIN is not necessarily spike-free. Uncalibrated.'),allow_nan=False))
