"""Restartable fixed-bank segment fitting. No cross-gap unit continuity assumed."""
from dataclasses import asdict,replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import NAMESPACE_URL,uuid5

import numpy as np

from .refine import refine,_components
from .transfer import matched_seeds
from ..objective import HISTORY


def _encode(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def _digest(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _load(path):
    envelope = json.loads(path.read_bytes())
    if _digest(envelope['data'])!=envelope['sha256']:
        raise ValueError('invalid checkpoint checksum')
    return envelope['data']


def _publish(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(_encode(dict(data=data,sha256=_digest(data))))
            f.flush()
            os.fsync(f.fileno())
            _load(tmp)
            os.link(tmp,path)  # Atomic no-replace publication on the same filesystem.
        finally:
            tmp.unlink(missing_ok=True)


def registry(previous,current,*,continuous,gain_nats):
    """Version matching on common measured support; mutual unique matches only."""
    edges = {}
    for unit,c in current:
        matches = []
        for old,a in previous:
            if (not continuous or unit.support_channel_ids!=old.support_channel_ids or a.shape!=c.shape
                    or gain_nats.get((old.key,unit.key),0.)<=0):
                continue
            if np.sum(a*c)>.95*np.linalg.norm(a)*np.linalg.norm(c):
                matches.append(old.key)
        edges[unit.key] = matches
    return {key:dict(parents=ids,status='continued' if len(ids)==1 and
                     sum(ids[0] in others for others in edges.values())==1 else 'identity_unresolved')
            for key,ids in edges.items()}


def _tiles(source,clock,channels,left,right,halo):
    # Fixed proposal tiles give both owners of a fractional boundary the same
    # medians, thresholds and IDs regardless of I/O chunking.
    for t in range(left//512*512,right,512):
        a,b = max(0,t-halo),min(clock.length,t+512+halo)
        block = source.read(clock.segment_id,a,b,channels)
        if block.start!=a or block.stop!=b or block.clock!=clock or block.channel_ids!=channels:
            raise ValueError('unexpected source window')
        yield t,block


def _spans(block):
    edges = np.flatnonzero(np.diff(np.r_[False,block.valid.all(axis=1),False]))
    for a,b in edges.reshape(-1,2):
        yield replace(block,start=int(block.start+a),raw=block.raw[a:b],valid=block.valid[a:b])


def session(source,clock,units,coefficients,noise,directory,*,source_sha256,core,origin=0,
            halo=192,resume=False,limit=None,max_candidates=512,max_component=8,shared_transient=False):
    """One segment, one frozen dictionary. Yield only accepted core checkpoints.

    Supply the current ingest digest, not a path. Resume rechecks previously
    consumed voltage, scale and validity bytes. No RNG or active solver crosses
    a checkpoint. Only complete windows contribute to the fixed-bank search.
    """
    units,coefficients = zip(*sorted(zip(units,coefficients,strict=True),key=lambda p:p[0].key))
    channels = units[0].support_channel_ids
    radius = len(coefficients[0])//2+3
    guard = radius+HISTORY
    if (clock.rate_hz is None or core<1 or not 0<=origin<core or halo<4*guard or
            len({u.key for u in units})!=len(units) or len(bytes.fromhex(source_sha256))!=32 or
            max_candidates<1 or not 1<=max_component<=16 or (limit is not None and limit<1)):
        raise ValueError('invalid segment, bank or budget')
    root = Path(directory)
    if not resume:
        root.mkdir()
    model = dict(units=[asdict(u) for u in units],coefficients=[c.tolist() for c in coefficients],
                 phi=noise.phi.tolist(),covariance=noise.covariance.tolist(),coordinates=noise.coordinates.tolist())
    manifest = dict(version='fixed-ar-v1',clock=asdict(clock),source=source_sha256,model=model,core=core,
                    origin=origin,halo=halo,max_candidates=max_candidates,max_component=max_component)
    if shared_transient:
        manifest['nuisance'] = 'shared_transient'
    config = _digest(manifest)
    if resume:
        if _digest(_load(root/'manifest.json'))!=config:
            raise ValueError('source, configuration or bank changed')
    else:
        _publish(root/'manifest.json',manifest)
    start = count = 0
    parent = config
    while start<clock.length:
        stop = min(clock.length,origin if not start and origin else start+core)
        path = root/f'core-{start:016d}.json'
        cached = _load(path) if resume and path.exists() else None
        left,right = max(0,start-halo),min(clock.length,stop+halo)
        candidates = []
        digest = hashlib.sha256()
        for t,block in _tiles(source,clock,channels,left,right,halo):
            digest.update(_encode([block.start,block.group_ids,block.gain_uv,block.offset_uv,block.operator_id,block.raw.dtype.str]))
            digest.update(np.ascontiguousarray(block.raw))
            digest.update(np.ascontiguousarray(block.valid))
            if cached is not None:
                continue
            for span in _spans(block):
                if len(span.raw)<2*guard+1:
                    continue
                for e in matched_seeds(span,units,coefficients):
                    if max(left,t)<=e.sample_index<min(right,t+512):
                        eid = str(uuid5(NAMESPACE_URL,_encode([source_sha256,clock.segment_id,e.key,e.sample_index]).decode()))
                        candidates.append(replace(e,event_id=eid))
                        if len(candidates)>max_candidates:
                            raise ValueError('event budget exceeded')
        key = dict(start=start,stop=stop,previous=parent,input=digest.hexdigest())
        if cached is not None:
            if cached['key']!=key:
                raise ValueError('input or checkpoint chain changed')
            record = cached
        else:
            block = source.read(clock.segment_id,left,right,channels)
            emitted,trace = [],[]
            for group in _components(candidates,radius):
                lo,hi = group[0].sample_index,group[-1].sample_index
                if hi<start-1 or lo>=stop+1:
                    continue
                if (len(group)>max_component or (left and lo-left<=2*guard) or
                        (right<clock.length and right-hi<=2*guard)):
                    raise ValueError('overlap exceeds budget or halo; increase before retry')
                result = refine(block,noise,units,coefficients,group,shared_transient=shared_transient)
                emitted.extend(asdict(e) for e in result.events if start<=e.sample_index+e.fractional_offset<stop)
                if start<=lo<stop:
                    trace.extend(result.trace)
            record = dict(key=key,events=emitted,trace=trace,invalid_frames=int((~block.valid[start-left:stop-left].all(axis=1)).sum()),
                          edge_exclusion=guard,stop='accepted_core')
            _publish(path,record)
            count += 1
        parent = _digest(record)
        start = stop
        yield record
        if limit is not None and count>=limit and start<clock.length:
            return
    marker = root/'complete.json'
    if resume and marker.exists():
        if _load(marker)!=parent:
            raise ValueError('completion mismatch')
    else:
        _publish(marker,parent)
