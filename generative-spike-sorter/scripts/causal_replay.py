"""Paced synthetic acquisition and long unpaced stability replay, not live hardware."""
from dataclasses import asdict
import hashlib
import json
import resource
import sys
from time import perf_counter,sleep
import numpy as np

from gensort.contracts import Block,Clock,Unit
from gensort.inference.causal import CausalFilter
from gensort.inference.transfer import matched_seeds
from gensort.model import fit_coefficients


RATE = 20000
CHANNELS = ('a','b','c','d')
WEIGHTS = np.array([-.8,-.4,.4,.2])


def packet(clock,start,raw):
    return Block(clock,start,CHANNELS,('g',)*4,raw,np.ones_like(raw,bool),(1.,)*4,(0.,)*4)


def source(seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(32000,4))
    truth = []
    for i,t in enumerate(range(150,31900,357)):
        q = rng.uniform(-.45,.45)
        truth.append(t+q)
        x = np.arange(-10,11)-q
        pulse = (6 if i%5==0 else 25)*np.exp(-.5*(x/1.6)**2)
        y[t-10:t+11] += pulse[:,None]*WEIGHTS
    return y,truth


def evaluate(events,truth):
    # Isolated injections, wider than twice the match radius apart.
    hits = {i for e in events for i,t in enumerate(truth) if abs(t-e.sample_index)<=1}
    return dict(hits=len(hits),events=len(events),truth=len(truth),precision=len(hits)/len(events) if events else None,
                recall=len(hits)/len(truth))


def replay(y,unit,c,repeats,*,paced):
    clock = Clock('replay','adc',len(y)*repeats,0.,RATE)
    stream = CausalFilter(clock,unit,c,projected_sd_uv=1.)
    digest = hashlib.sha256()
    latencies,counts,peaks = [],[],[]
    start = perf_counter()
    for cycle in range(repeats):
        events = []
        for left in range(0,len(y),32):
            index = left+cycle*len(y)
            if paced:
                delay = start+(index+31)/RATE-perf_counter()
                if delay>0:
                    sleep(delay)
            batch = stream.push(packet(clock,index,y[left:left+32]))
            if paced and batch:
                elapsed = perf_counter()-start
                latencies.extend(1000*(elapsed-e.time_seconds) for e in batch)
            events.extend(batch)
        digest.update(json.dumps([asdict(e) for e in events],sort_keys=True,allow_nan=False).encode())
        counts.append(len(events))
        peaks.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    timing = dict(elapsed_s=perf_counter()-start,peak_rss_kib=peaks[-1],rss_peak_after_first_cycle_kib=peaks[0])
    if paced:
        timing.update(median_ms=float(np.median(latencies)),p99_ms=float(np.percentile(latencies,99)),
                      worst_ms=max(latencies),misses_5ms=sum(v>5 for v in latencies))
    return dict(frames=clock.length,cycles=repeats,first_count=counts[0],min_count=min(counts),max_count=max(counts),
                sha256=digest.hexdigest(),state_array_bytes=stream.state_bytes,dropped=stream.dropped_frames),timing,events


if __name__=='__main__':
    u = Unit(unit_id='a',template_version='v',baseline_amplitude_uv=40.,reference_grid_id='physical',
             baseline_status='declared_reference',calibration_record_id='fixed',support_channel_ids=CHANNELS,group_ids=('g',))
    pulse = np.exp(-.5*(np.arange(-10,11)/1.5)**2)[:,None]*WEIGHTS
    coeff = fit_coefficients(pulse/np.linalg.norm(pulse))
    y,truth = source(45109)
    short,ts,events = replay(y,u,coeff,1,paced=True)
    offline = matched_seeds(packet(Clock('replay','adc',len(y),0.,RATE),0,y),[u],[coeff])
    long,tl,_ = replay(y,u,coeff,40,paced=False)
    print(json.dumps(dict(seed=45109,paced=short,unpaced=long,causal=evaluate(events,truth),
                          offline=evaluate(offline,truth)),allow_nan=False))
    print(json.dumps(dict(paced=ts,unpaced=tl),allow_nan=False),file=sys.stderr)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
