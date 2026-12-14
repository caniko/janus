"""Frozen public recording audit. Labels and scoring stay outside the voltage solver."""
from dataclasses import asdict,replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import torch
from collision_audit import trains,hard
from fetch_montague import FOLLOWING, FRAMES, TARGET
from gensort.contracts import Block,Clock
from gensort.inference import discover
from gensort.inference.transfer import integer_kernel
from gensort.inference.wideband import spike_band,sort_ring,residual
from gensort.readers import NCS


def gin():
    with NCS([f'data/gate_a/ncs/CSC{i}.ncs' for i in (1,2,4,5)],clock_id='gin',group_id='CSC') as r:
        for k,c in r.clocks.items():
            yield r.read(k,0,c.length,r.channel_ids)


def dandi(*, following=False):
    with np.load(FOLLOWING if following else TARGET,allow_pickle=False) as z:
        m = json.loads(str(z['metadata']))
        y,t = z['counts'],z['times']
    if (m.get('first_frame',0)!=(FRAMES if following else 0) or y.shape!=(FRAMES,8)
            or t.shape!=(FRAMES+1,) or not np.isfinite(t).all()
            or sha256(y).hexdigest()!=m['counts_sha256'] or sha256(t).hexdigest()!=m['timestamps_sha256']
            or np.max(abs(t-t[0]-np.arange(len(t))/30000))>.5/30000):
        raise ValueError('digest or clock mismatch')
    return Block(Clock('0','montague:nominal',len(y),float(t[0]),30000.),0,tuple(m['channels']),tuple(m['groups']),
                 y,np.ones_like(y,bool),tuple(m['gain']),tuple(m['offset']))


def first_group(b):
    return replace(b,channel_ids=b.channel_ids[:4],group_ids=b.group_ids[:4],raw=b.raw[:,:4],valid=b.valid[:,:4],
                   gain_uv=b.gain_uv[:4],offset_uv=b.offset_uv[:4])


def tie_repro(b):
    b = replace(b,raw=b.raw[:320000],valid=b.valid[:320000])
    rows = []
    for shared in (False,True):
        r = discover(b,shared_windows=shared)
        feats = r.transform['features']
        centers = [r.candidates[i]['sample_index'] for i in r.transform['keys']]
        rows.append(dict(shared=shared,rows=len(feats),unique_scores=len(np.unique(feats,axis=0)),
                         unique_centers=len(set(centers)),status=r.status,reason=r.transform.get('reason')))
    return rows


def hybrid(source,seed):
    # Tail windows excluded from pilot selection. No real-data bank is reused.
    fs = source.clock.rate_hz
    n = int(6*fs)
    b = first_group(source)
    cut = replace(b,start=b.stop-n,raw=b.raw[-n:],valid=b.valid[-n:])
    y = cut.voltage()
    band = spike_band(cut)
    sd = np.median(abs(band.raw),axis=0)/.67448975
    rng = np.random.default_rng(seed)
    reference = {'a':[],'b':[]}
    tags = []
    for i,origin in enumerate(np.arange(.1,5.9,.05)):
        kind = ('isolated','burst','collision')[i%3]
        for k,key in enumerate(reference):
            at = origin+(k*.00012 if kind=='collision' else k*.018)
            pulses = [(at,1.)]
            if kind=='burst':
                pulses.append((at+.003,.55))
            for center,scale in pulses:
                q = center*fs+rng.uniform(-.45,.45)
                j = round(q)
                x = (np.arange(j-45,j+46)-q)/fs*1000
                footprint = np.array([-.10,.12,.17,-.15])
                footprint[k] = -1.
                shape = 1/(1+(x/(.085+.018*k))**2)-.35*np.exp(-.5*((x-.27)/.125)**2)
                y[j-45:j+46] += (19*scale*sd[k])*shape[:,None]*footprint
                reference[key].append(q*band.clock.rate_hz/fs)
                if k==0:
                    tags.append(kind)
    return spike_band(replace(cut,raw=y,gain_uv=(1.,)*4,offset_uv=(0.,)*4)),reference,tags


def metrics(ref,out,rate,tags=None):
    from gensort.evaluation import _match_times
    tol = .0002*rate
    row = hard(ref,out,tol)
    mapped = {k:out[v] for k,v in row['mapping'].items()}
    n = sum(map(len,mapped.values()))
    total = sum(map(len,ref.values()))
    row.update(mapped_precision=row['tp']/n if n else None,recall=row['tp']/total,
               mapped_f1=2*row['tp']/(total+n),mapped_events=n,
               median_us=None if not row['tp'] else row['median_absolute_samples']*1e6/rate)
    if tags:
        hits = {k:0 for k in tags}
        for key,times in ref.items():
            for i,_ in _match_times(np.array(times),np.array(mapped.get(key,[])),tol):
                hits[tags[i]] += 1
        row['by_type_recall'] = {k:v/(len(ref)*tags.count(k)) for k,v in hits.items()}
    return row


def energy(objective,y):
    z = next(objective.whiten(torch.from_numpy(y))).numpy()
    power = (z*z).sum(axis=0)
    return dict(mean_square=float(power.sum()/z.size),lag_1_to_8=[float(np.mean((z[i:]*z[:-i]).sum(axis=0)/power))
                                                               for i in range(1,9)])


def diagnostics(b,r):
    events = r.refinement.events
    rate = b.clock.rate_hz
    times = trains(events)
    scale = np.median(abs(b.raw),axis=0)/.67448975
    units = []
    for u,c in zip(r.units,r.coefficients,strict=True):
        ts = np.array(times.get(u.unit_id,[]))
        isi = np.diff(ts)/rate
        wave = integer_kernel(u,c)
        primary = np.argmax(abs(wave).max(axis=0)/scale)
        other = np.flatnonzero(np.array(b.group_ids)!=b.group_ids[primary])
        sta = None
        if len(ts) and len(other):
            centers = np.rint(ts).astype(int)-b.start
            indices = centers[:,None]+np.arange(-len(c)//2+1,len(c)//2+1)
            sta = float(abs(b.raw[indices][:,:,other].mean(axis=0)/scale[other]).max())
        units.append(dict(id=u.unit_id,count=len(ts),peak_snr=float((abs(wave)/scale).max()),
                          isi_lt_1ms=float(np.mean(isi<.001)) if len(isi) else None,
                          other_group_sta_peak_over_mad=sta,sta_overlap_flag=bool(sta is not None and sta>=5)))
    ccg = []
    for a,d in combinations(sorted(times),2):
        edges = np.array(times[a])[:,None]+np.array([-10,-2,2,10])*rate/1000
        before,near,after = np.diff(np.searchsorted(times[d],edges),axis=1).sum(axis=0).tolist()
        ccg.append(dict(pair=[a,d],before_2_10ms=before,within_2ms=near,after_2_10ms=after,
                        asymmetry=(after-before)/(after+before) if after+before else None))
    obj = r.noise.condition(b.valid)
    error = residual(b,r)
    corr = obj.diagnostics(torch.from_numpy(error))
    return dict(segment=b.clock.segment_id,fs=rate,analyzed_frames=len(b.raw),edge_frames=b.start,
                discovery=[dict(status=g.status,contacts=len(g.candidates),units=len(g.units)) for g in r.discoveries],
                units=units,active_units=len(times),events=len(events),proposals=len(r.seeds),
                rejected=len(r.refinement.rejected),truncated=sum(t.get('truncated',False) for t in r.refinement.trace),
                event_sha256=sha256(json.dumps([asdict(e) for e in events],sort_keys=True).encode()).hexdigest(),
                burst_ccg=ccg,background_rows=r.support,ar=r.noise.phi.tolist(),covariance=r.noise.covariance.tolist(),
                pre=energy(obj,b.raw),post=energy(obj,error),noise_screen=corr['status'],
                status='provisional' if events else 'abstain')


def run():
    sources = list(gin())
    d = dandi()
    rows = dict(gin=[],dandi4=[],dandi8=[])
    for name,blocks in [('gin',sources),('dandi4',[first_group(d)]),('dandi8',[d])]:
        for source in blocks:
            b = spike_band(source)
            rows[name].append(diagnostics(b,sort_ring(b)))
    injected = {}
    for name,source,seed in [('gin',sources[-1],30293),('dandi',d,83911)]:
        b,_,_ = hybrid(source,seed)
        r = sort_ring(b)
        injected[name] = dict(seed=seed,diagnostics=diagnostics(b,r),times=trains(r.refinement.events),
                              voltage_sha256=sha256(b.raw).hexdigest())
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    for name,source in [('gin',sources[-1]),('dandi',d)]:
        item = injected[name]
        b,ref,tags = hybrid(source,item['seed'])
        item['scores'] = metrics(ref,item.pop('times'),b.clock.rate_hz,tags)
    return dict(recordings=rows,hybrid=injected)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if '--repro' in sys.argv:
        print(json.dumps(tie_repro(next(gin()))))
    else:
        print(json.dumps(run(),allow_nan=False))
