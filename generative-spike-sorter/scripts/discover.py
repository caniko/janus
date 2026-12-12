"""Blind CPU proposal run. Provide only measured voltage or four synchronized NCS files."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from gensort.contracts import Block, Clock, parse, payload
from gensort.inference import discover
from gensort.model import render
from gensort.readers import NCS


def digest(x):
    return sha256(x.tobytes(order='C')).hexdigest()


def summarize(block, output):
    start = time.monotonic()
    r = discover(block)
    fs = block.clock.rate_hz
    tables = payload(r.units, r.events)
    parse(tables, (block.clock,), dict(zip(block.channel_ids, block.group_ids)))
    arrays = {k:v for k,v in r.transform.items() if isinstance(v,np.ndarray)}
    arrays['coefficients'] = np.asarray(r.coefficients, dtype='<f8')
    arrays['positions'] = np.array([e.sample_index for e in r.events], dtype='<i8')
    arrays['relative'] = np.array([e.amplitude_rel for e in r.events], dtype='<f8')
    np.savez(output/'arrays.npz', **arrays)
    y = block.voltage()
    valid = block.valid.all(axis=1)
    if not valid.any():
        raise ValueError('no jointly observed samples')
    residual = np.zeros_like(y)
    residual[valid] = y[valid]-r.noise.get('center', 0.)
    window = Clock(block.clock.segment_id, block.clock.clock_id, len(y),
                   block.clock.seconds(block.start), fs)
    trains, summaries = [], []
    for unit, coeff in zip(r.units, r.coefficients):
        events = [e for e in r.events if e.key == unit.key]
        indices = torch.tensor([e.sample_index for e in events])
        trains.append(indices.numpy())
        waveform = (coeff*unit.baseline_amplitude_uv)
        summaries.append(dict(id=unit.unit_id, count=len(events),
                              peak_uv=np.max(abs((4*waveform[1:-1]+waveform[:-2]+waveform[2:])/6),axis=0).tolist(),
                              isi_ms=np.percentile(np.diff(trains[-1])*1000/fs,[0,50,100]).tolist()))
        # Bounded batches, no waveform across segment boundaries.
        for lo in range(0,len(events),512):
            part = events[lo:lo+512]
            prediction = render(window, indices[lo:lo+512]-block.start, torch.zeros(len(part),dtype=torch.float64),
                                torch.tensor([e.amplitude_rel for e in part], dtype=torch.float64),
                                torch.full((len(part),),unit.baseline_amplitude_uv,dtype=torch.float64),
                                torch.from_numpy(coeff).expand(len(part),-1,-1)).numpy()
            residual[valid] -= prediction[valid]
    ccg = {}
    for i, a in enumerate(trains):
        for j, b in enumerate(trains[:i]):
            bins = np.zeros(21, dtype=int)
            for t in a:
                left, right = np.searchsorted(b, t+np.array([-10.5,10.5])*fs/1000)
                bins += np.histogram((b[left:right]-t)*1000/fs, np.arange(-10.5,11))[0]
            ccg[f'{j}-{i}'] = bins.tolist()
    adjacent = valid[1:] & valid[:-1]
    lag = None
    if adjacent.any():
        lag = (residual[:-1][adjacent].T @ residual[1:][adjacent]/int(adjacent.sum())).tolist()
    details = dict(tables=tables, candidates=r.candidates, noise={k:np.asarray(v).tolist() for k,v in r.noise.items()})
    encoded = json.dumps(details, sort_keys=True, allow_nan=False).encode()
    (output/'proposals.json').write_bytes(encoded)
    return dict(status=r.status, flags=r.flags, backend=r.initializer_id, scores=r.score_type,
                reason=r.transform.get('reason'), diagnostics=r.diagnostics, units=summaries,
                candidate_status=Counter(x['status'] for x in r.candidates), ccg_ms_minus10_to10=ccg,
                observed_frames=int(valid.sum()), excluded_frames=int((~valid).sum()),
                raw_rms_uv=np.sqrt(np.mean(y[valid]**2,axis=0)).tolist(),
                centered_residual_rms_uv=np.sqrt(np.mean(residual[valid]**2,axis=0)).tolist(),
                residual_lag1_moment_uv2=lag, noise=r.noise and details['noise'],
                hashes={k:digest(v) for k,v in arrays.items()} | dict(raw=digest(block.raw), valid=digest(block.valid),
                       proposals=sha256(encoded).hexdigest(), residual=digest(residual)),
                seconds=time.monotonic()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--voltage-uv',type=Path)
    source.add_argument('--ncs',type=Path,nargs=4)
    p.add_argument('--rate-hz',type=float)
    p.add_argument('--group',required=True)
    p.add_argument('--clock',required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True,exist_ok=False)
    reports = []
    if args.ncs:
        with NCS(args.ncs, clock_id=args.clock, group_id=args.group) as reader:
            remaining = 10.
            for sid, clock in reader.clocks.items():
                if remaining <= 1e-12:
                    break
                n = min(clock.length, int(np.ceil(remaining*clock.rate_hz)))
                block = reader.read(sid,0,n,reader.channel_ids)
                folder = args.output/sid
                folder.mkdir()
                np.save(folder/'first_counts.npy',block.raw[:128])
                reports.append(dict(segment=sid, origin_s=clock.origin_s, rate_hz=clock.rate_hz,
                                    frames=n, reason=reader.reasons[sid], first_record=reader.offsets[sid][0][1],
                                    channels=reader.channel_ids, gains_uv=reader.gains, result=summarize(block,folder)))
                remaining -= n/clock.rate_hz
            if remaining > 1e-12:
                raise ValueError('fewer than ten acquired seconds')
            sources = [dict(path=str(path), size=path.stat().st_size, header=header)
                       for path,header in zip(reader.paths,reader.headers)]
            report = dict(sources=sources, clock_id=args.clock, group_id=args.group, segments=reports,
                          hash_scope='selected raw counts and validity; not whole source')
    else:
        y = np.load(args.voltage_uv, allow_pickle=False)
        if y.ndim != 2 or y.dtype != np.float64:
            raise ValueError('expected float64 measured voltage')
        n = y.shape[1]
        block = Block(Clock('0',args.clock,len(y),0.,args.rate_hz),0,tuple(map(str,range(n))),
                      (args.group,)*n,y,np.ones_like(y,bool),(1.,)*n,(0.,)*n)
        report = summarize(block,args.output)
    forbidden = {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
    if forbidden:
        raise RuntimeError(f'unexpected fit imports: {forbidden}')
    (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
