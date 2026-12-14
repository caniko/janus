"""CPU engineering prototype: four NCS channels, independent segment dictionaries."""
import argparse
from dataclasses import asdict,replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from gensort.contracts import CONVENTION
from gensort.inference import discover
from gensort.inference.session import session,_digest,_publish,_load
from gensort.inference.transient import contrasts
from gensort.objective import fit_noise
from gensort.readers import NCS


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class Centered:
    def __init__(self,source,center):
        self.source,self.center = source,center

    def read(self,s,a,b,channels):
        block = self.source.read(s,a,b,channels)
        return replace(block,offset_uv=tuple(x-z for x,z in zip(block.offset_uv,self.center,strict=True)))


def process(source,clock,root,config):
    sid = clock.segment_id
    length = min(clock.length,config['adapt'])
    x = source.read(sid,0,length,source.channel_ids)
    result = discover(x,align_extrema=True)
    record = dict(clock=asdict(clock),boundary=source.reasons[sid],adaptation_frames=length,
                  discovery=result.status,flags=result.flags,candidates=len(result.candidates),
                  reason=result.transform.get('reason'),units=len(result.units),events=0,processed_frames=0)
    if not result.units:
        return record | dict(status='abstain_no_bank')
    clean = np.ones(length,bool)
    radius = len(result.coefficients[0])//2+10
    for candidate in result.candidates:
        t = candidate['sample_index']
        clean[max(0,t-radius):t+radius+1] = False
    center = result.noise['center']
    try:
        coords = contrasts(len(x.channel_ids)) if config['shared_transient'] else None
        noise,n = fit_noise(x.voltage()-center,x.valid,clean,coordinates=coords)
    except (ValueError,np.linalg.LinAlgError) as exc:
        return record | dict(status='abstain_noise_fit',reason=str(exc))
    directory = root/f'segment-{sid}'
    h = hashlib.sha256()
    count = excluded = truncated = 0
    for core in session(Centered(source,center),clock,result.units,result.coefficients,noise,directory,
                        source_sha256=_digest(config['inputs']),core=config['core'],halo=config['halo'],
                        shared_transient=config['shared_transient'],resume=(directory/'manifest.json').exists()):
        h.update(bytes.fromhex(_digest(core)))
        count += len(core['events'])
        excluded += core['invalid_frames']
        truncated += sum(t.get('truncated',False) for t in core['trace'])
    return record | dict(status='processed',events=count,processed_frames=clock.length,invalid_frames=excluded,
                         segment_sha256=h.hexdigest(),center_uv=center.tolist(),noise_rows=n,truncated=truncated)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ncs',type=Path,nargs=4,required=True)
    p.add_argument('--group',required=True)
    p.add_argument('--clock',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--adapt',type=int,default=320000)
    p.add_argument('--core',type=int,default=16384)
    p.add_argument('--halo',type=int,default=256)
    p.add_argument('--shared-transient',action='store_true',
                   help='profile a common voltage and withhold spike/pickup aliases in core traces')
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if not (256<=a.adapt<=320000 and 128<=a.core<=65536 and 64<=a.halo<=4096):
        p.error('invalid adaptation, core or halo budget')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pkg = Path(__file__).resolve().parents[1]/'src/gensort'
    config = dict(inputs=[dict(name=x.name,sha256=digest(x)) for x in a.ncs],clock=a.clock,group=a.group,
                  core=a.core,halo=a.halo,adapt=a.adapt,precision='float64',backend='cpu',
                  shared_transient=a.shared_transient,
                  python=platform.python_version(),machine=platform.machine(),
                  versions={k:version(k) for k in ('torch','numpy','scipy','isosplit5')},
                  source=_digest({str(x.relative_to(pkg)):digest(x) for x in sorted(pkg.rglob('*.py'))}),
                  command_sha256=digest(Path(__file__)))
    output = a.output
    if a.resume:
        if _load(output/'config.json')!=config:
            raise ValueError('input or configuration mismatch')
    else:
        output.mkdir()
        _publish(output/'config.json',config)
    with NCS(a.ncs,clock_id=a.clock,group_id=a.group) as reader:
        segments = [process(reader,c,output,config) for c in reader.clocks.values()]
        run = dict(schema_version=2,amplitude_convention=CONVENTION,configuration=_digest(config),
                   channel_ids=list(reader.channel_ids),gain_uv=list(reader.gains),stored_polarity=True,
                   declared_inversion=[h.get('-InputInverted') for h in reader.headers],segments=segments,
                   scope='engineering prototype; fixed geometry; uncalibrated profile scores; no cross-gap identity',
                   status='complete' if all(s['status']=='processed' for s in segments) else 'incomplete_abstentions')
    marker = output/'run.json'
    if marker.exists():
        if _load(marker)!=run:
            raise ValueError('completed run differs')
    else:
        _publish(marker,run)
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1','gensort.reference_scores'}.intersection(sys.modules)
    print(json.dumps(run,sort_keys=True,allow_nan=False))
    return 0 if run['status']=='complete' else 2


if __name__=='__main__':
    raise SystemExit(main())
