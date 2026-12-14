"""CPU stage wall times on unlabelled voltage. One fresh process per source."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict,replace
from hashlib import sha256
import os
import threading
import json
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter
import numpy as np
import torch
from fetch_dense import TARGET
from real_qualification import gin,dandi,diagnostics
from gensort.contracts import Block,Clock
from gensort.inference import _noise,_detect,cluster,discover
from gensort.inference.alternatives import profiles
from gensort.inference.burst import history
from gensort.inference.explicit import background
from gensort.inference.refine import refine,_components
from gensort.inference.transfer import matched_seeds
from gensort.inference.waveform import fit_waveforms
from gensort.inference.wideband import spike_band,production,_ring_bank,_local_partners
from gensort.inference.footprint import split_footprints
from gensort.inference.proposal_bank import proposal_bank, collision_pairs
from gensort.objective import fit_noise,HISTORY


def acquire(name):
    if name=='gin':
        return list(gin())
    if name=='dandi':
        return [dandi()]
    if name!='dense':
        raise ValueError(name)
    with np.load(TARGET,allow_pickle=False) as z:
        m = json.loads(str(z['metadata']))
        y = z['counts']
    # Adjacent four-contact proposal windows, not physical tetrodes.
    if sha256(y).hexdigest()!=m['voltage_sha256'] or np.any(np.diff(np.array(m['positions'])[:,1])<0):
        raise ValueError('bad voltage or unexpected depth order')
    return [Block(Clock('0','kampff',len(y),0.,30000.),0,tuple(map(str,range(32))),
                  tuple(str(i//4) for i in range(32)),y,np.ones_like(y,bool),(m['gain'],)*32,(m['offset'],)*32)]


def audit_updates(b,r):
    # Fixed-budget shadow update. Do not select or refit the reported sorter on these data.
    n = min(len(b.raw),int(b.clock.rate_hz*2))
    clock = replace(b.clock,length=n,origin_s=b.clock.seconds(b.start))
    part = replace(b,clock=clock,start=0,raw=b.raw[:n],valid=b.valid[:n])
    bank,histories = [],[]
    for unit,c in zip(r.units,r.coefficients):
        h = len(c)//2+2+HISTORY
        times = [e.sample_index-b.start+e.fractional_offset for e in r.refinement.events if e.key==unit.key
                 and h<=e.sample_index-b.start<n-h]
        if len(times)>=8:
            histories.append(history({unit.key:times},[unit.key],part.valid.all(axis=1),clock.rate_hz))
            bank.append(c*unit.baseline_amplitude_uv)
    if not bank:
        return dict(status='insufficient_support')
    result = fit_waveforms(part,r.noise,histories,np.stack(bank),iterations=4)
    return dict(status='shadow_only',version=result.version,trace=result.trace)


def audit_profiles(b,r,noise_status):
    # First 16 isolated accepted components, no whole-trace unit-by-time design.
    if not r.units:
        return []
    bank = {u.key:(u,c) for u,c in zip(r.units,r.coefficients)}
    radius = len(r.coefficients[0])//2+3
    rows = []
    for group in _components(r.refinement.events,radius):
        pad = radius+HISTORY
        lo,hi = group[0].sample_index-pad,group[-1].sample_index+pad+1
        if lo<b.start or hi>b.stop or len(group)>4:
            continue
        clock = replace(b.clock,length=hi-lo,origin_s=b.clock.seconds(lo))
        sl = slice(lo-b.start,hi-b.start)
        part = replace(b,clock=clock,start=0,raw=b.raw[sl],valid=b.valid[sl])
        local = [replace(e,sample_index=e.sample_index-lo,time_seconds=clock.seconds(e.sample_index-lo,e.fractional_offset)) for e in group]
        result = profiles(part,r.noise,bank,local,noise_status=noise_status,budget=16)
        rows.append(dict(start=lo,alternatives=len(result['alternatives']),truncated=result['active_set_truncated'],
                         best=result['alternatives'][0]['kind']))
        if len(rows)==16:
            break
    return rows


@contextmanager
def stage_times():
    # Local CPython call edges, exclusive of nested named stages. Native worker wait included.
    mon = sys.monitoring
    stages = {acquire:'input',spike_band:'filter',_noise:'whitening',fit_noise:'whitening',background:'whitening',
              cluster:'pca_isosplit',_detect:'proposal',matched_seeds:'proposal',refine:'refinement',
              discover:'dictionary_and_alignment',proposal_bank:'dictionary_and_alignment',
              _ring_bank:'dictionary_and_alignment',split_footprints:'spatial_split',
              collision_pairs:'dictionary_and_alignment',_local_partners:'proposal',
              audit_updates:'burst_update',audit_profiles:'uncertainty',
              diagnostics:'residual_sta_ccg',emit:'output'}
    names = {fn.__code__:label for fn,label in stages.items()}
    durations = Counter({k:0. for k in names.values()})
    stack = []
    peaks = Counter({k:0 for k in names.values()})
    done = threading.Event()
    page_kib = os.sysconf('SC_PAGE_SIZE')//1024
    def sample():
        # Linux process RSS, not deltas or the cumulative high-water mark.
        with open('/proc/self/statm') as stat:
            while not done.wait(.005):
                current = stack[-1:]  # Snapshot the active stage before I/O releases the GIL.
                if current:
                    stage = current[0][2]
                    stat.seek(0)
                    peaks[stage] = max(peaks[stage], int(stat.readline().split()[1])*page_kib)
    worker = threading.Thread(target=sample)
    def enter(code,offset):
        stack.append([perf_counter(),0.,names[code]])
    def leave(code,offset,value):
        t,child,stage = stack.pop()
        elapsed = perf_counter()-t
        durations[stage] += elapsed-child
        if stack:
            stack[-1][1] += elapsed
    # Time each component from generator yield to resume. Exclude the
    # separate uncertainty audit, which walks the same generator on winners.
    components = {}
    active = None
    def begin_component(code,offset,group):
        nonlocal active
        if stack and stack[-1][2]=='refinement':
            n = len(group)
            label = '1' if n==1 else '2-8' if n<=8 else '9-16' if n<=16 else '17-32' if n<=32 else '33+'
            row = components.setdefault(label,dict(components=0,seeds=0,wall_s=0.))
            row['components'] += 1
            row['seeds'] += n
            active = row,perf_counter()
    def end_component(code,offset):
        nonlocal active
        if active is not None:
            row,start = active
            row['wall_s'] += perf_counter()-start
            active = None
    mon.use_tool_id(mon.PROFILER_ID,'sorter-stages')
    try:
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_START,enter)
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_RETURN,leave)
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_YIELD,begin_component)
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_RESUME,end_component)
        mon.set_local_events(mon.PROFILER_ID,_components.__code__,mon.events.PY_YIELD|mon.events.PY_RESUME)
        for code in names:
            mon.set_local_events(mon.PROFILER_ID,code,mon.events.PY_START|mon.events.PY_RETURN)
        worker.start()
        yield durations,peaks,components
    finally:
        done.set()
        if worker.ident is not None:
            worker.join()
        for code in names:
            mon.set_local_events(mon.PROFILER_ID,code,0)
        mon.set_local_events(mon.PROFILER_ID,_components.__code__,0)
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_YIELD,None)
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_RESUME,None)
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_START,None)
        mon.register_callback(mon.PROFILER_ID,mon.events.PY_RETURN,None)
        mon.free_tool_id(mon.PROFILER_ID)


def emit(handle,r,report):
    data = json.dumps(dict(events=[asdict(e) for e in r.refinement.events],report=report),allow_nan=False).encode()
    handle.write(data)
    handle.flush()
    return sha256(data).hexdigest()


def measure(name):
    results = []
    with stage_times() as (stages,peaks,components),tempfile.TemporaryFile() as output:
        start = perf_counter()
        for raw in acquire(name):
            b = spike_band(raw)
            r = production(b)
            report = diagnostics(b,r)
            report['burst_update'] = audit_updates(b,r)
            report['profiles'] = audit_profiles(b,r,report['noise_screen'])
            digest = emit(output,r,report)
            results.append(dict(frames=len(raw.raw),channels=len(raw.channel_ids),seconds=len(raw.raw)/raw.clock.rate_hz,
                                units=report['active_units'],proposals=len(r.seeds),events=report['events'],
                                sha256=report['event_sha256'],output_hash=digest,updates=report['burst_update']['status'],
                                profiles=len(report['profiles']),noise=report['noise_screen']))
        wall = perf_counter()-start
        timings = dict(wall_s=wall,stage_s=dict(stages),other_s=wall-sum(stages.values()),output_bytes=output.tell(),
                       refinement_by_seeds=components,
                       sampled_peak_rss_kib={k:v or None for k,v in peaks.items()},
                       max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(name=name,segments=results,timing=timings)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(measure(sys.argv[1]),allow_nan=False))
