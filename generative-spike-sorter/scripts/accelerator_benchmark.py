"""Compare projection kernels with the independent SciPy CPU path."""
import json
import sys
import torch
from dense_profile import measure,local_candidates


def compare(ref,events):
    if [e['unit_id'] for e in events]!=[e['unit_id'] for e in ref]:
        raise ValueError('count or matched identities differ')
    dt = max(abs(a['sample_index']-b['sample_index']+a['fractional_offset']-b['fractional_offset'])
             for a,b in zip(events,ref))
    da = max(abs(a['amplitude_rel']-b['amplitude_rel']) for a,b in zip(events,ref))
    return dict(max_dt_samples=dt,max_da_rel=da,within_tolerance=dt<=1e-6 and da<=1e-6)


def profile(device):
    count = 0
    def proposals(block,atom):
        nonlocal count
        result = local_candidates(block,atom,backend=device)
        count += len(result)
        return result
    row,time,events = measure(4096,32,1,93413,propose=proposals,full=True)
    row.update(device=device,candidates_including_halos=count)
    time['peak_vram_bytes'] = torch.cuda.max_memory_allocated() if device=='cuda' else None
    return row,time,events


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,times = [],[]
    devices = ['reference','cpu']+(['cuda'] if torch.cuda.is_available() else [])
    for device in devices:
        for trial in ('first','warm'):
            row,time,events = profile(device)
            if not rows:
                reference = events
            rows.append(dict(**row,trial=trial,**compare(reference,events)))
            times.append(dict(**time,device=device,trial=trial))
    print(json.dumps(dict(torch=torch.__version__,cuda_available=torch.cuda.is_available(),runs=rows),allow_nan=False))
    print(json.dumps(times),file=sys.stderr)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
