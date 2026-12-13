"""Descriptive only: original transductive event times saw all contacts and windows."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from train_mixing import bands,rows,witness
from gensort.inference.mixing import screen
from gensort.objective import fit_noise,HISTORY


def replay(key):
    frozen = json.loads(Path('verification/paired_range_seals.json').read_text())['predictions'][key]
    data = Path(f'runs/{key}-range-1.json').read_bytes()
    if sha256(data).hexdigest()!=frozen['sha256'][0]:
        raise ValueError('original train digest mismatch')
    trace = json.loads(data)['trace']
    blocks = tuple(bands(key))
    out = {'innovation':{},'overlap':{}}
    for g in range(8):
        core = [witness(b,g).raw for b in blocks]
        signals = [np.column_stack((x,witness(b,g^1).raw)) for x,b in zip(core,blocks)]
        valid = np.ones(signals[0].shape,bool)
        # Same training-only robust innovation transform for both frozen arms.
        clean = np.ones(len(valid),bool)
        for t in trace['innovation']['stages']['trigger'][str(g)]:
            j = t-blocks[0].start
            if 0<=j<len(clean):
                clean[max(0,j-32):j+33] = False
        noise,_ = fit_noise(signals[0],valid,clean)
        op = noise.condition(valid)
        response = [next(op.whiten(torch.from_numpy(y))).numpy()[:,4:] for y in signals]
        for arm,result in out.items():
            for uid,events in trace[arm]['stages']['final'].items():
                if uid.split(':')[1]!=str(g):
                    continue
                samples = []
                for b in blocks:
                    t = np.asarray(events)-round(b.clock.seconds(b.start)*15000)
                    j = np.floor(t+.5).astype(int)
                    samples.append(t[(j>=HISTORY+7)&(j<len(valid)-7)])
                if len(samples[0])<40:
                    result[uid] = dict(events=list(map(len,samples)),decision='insufficient_support')
                    continue
                # The sealed trains contain times but no gains. Estimate a
                # gain proxy from the witness norm, never observer voltage.
                windows = []
                for i,(t,x,y) in enumerate(zip(samples,core,response)):
                    idx = np.floor(t+.5).astype(int)[:,None]+np.arange(-7,8)
                    snippets = x[idx]
                    energy = np.linalg.norm(snippets,axis=(1,2))
                    if not i:
                        first = np.median(snippets,axis=0)
                        pulse = first[:,np.argmax(np.sum(first**2,axis=0))]
                        baseline = np.median(energy)
                    windows.append(rows(t,energy/baseline,x,y,pulse))
                result[uid] = screen(windows,15000.)
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(sys.argv[1]),allow_nan=False))
