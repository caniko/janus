"""Offline spike-band analysis of a complete synchronized, regular segment."""
from dataclasses import dataclass,replace
import numpy as np
import torch
from scipy.signal import butter,sosfiltfilt,resample_poly

from . import discover
from .explicit import background
from .proposal_bank import proposal_bank
from .refine import refine
from .transfer import matched_seeds
from ..contracts import Block,Clock
from ..model import render
from ..objective import fit_noise


def spike_band(source):
    """New analysis grid, not a relabeling of acquisition samples. Never bridge gaps."""
    fs = source.clock.rate_hz
    if (fs is None or fs<15000 or source.operator_id!='measured_uv' or not source.valid.all()
            or len(source.raw)<fs*.1):
        raise ValueError('requires at least 100 ms of contiguous regular wideband voltage')
    factor = 2 if fs>=30000 else 1
    sos = butter(3,[300,6000],fs=fs,btype='bandpass',output='sos')
    y = sosfiltfilt(sos,source.voltage(),axis=0)
    if factor>1:
        y = resample_poly(y,1,factor,axis=0)
    # Exclude filter startup/tail, retaining the segment-local analysis index.
    clock = Clock(source.clock.segment_id,source.clock.clock_id+':spike-band',len(y),
                  source.clock.seconds(source.start),fs/factor)
    edge = int(np.ceil(.010*clock.rate_hz))
    clean = np.ascontiguousarray(y[edge:-edge])
    d = len(source.channel_ids)
    return Block(clock,edge,source.channel_ids,source.group_ids,clean,np.ones_like(clean,bool),(1.,)*d,(0.,)*d)


@dataclass(frozen=True)
class Ring:
    discoveries: tuple
    noise: object
    support: int
    units: tuple
    coefficients: tuple
    seeds: tuple
    refinement: object


def sort_ring(block):
    """Local unknown dictionaries, joint AR covariance and collision hypotheses."""
    units,coeff,discoveries = [],[],[]
    clean = np.ones(len(block.raw),bool)
    groups = tuple(dict.fromkeys(block.group_ids))
    for group in groups:
        ix = [i for i,g in enumerate(block.group_ids) if g==group]
        local = replace(block,raw=block.raw[:,ix],valid=block.valid[:,ix],group_ids=(group,)*len(ix),
                        channel_ids=tuple(block.channel_ids[i] for i in ix),
                        gain_uv=tuple(block.gain_uv[i] for i in ix),offset_uv=tuple(block.offset_uv[i] for i in ix))
        r = discover(local,align_extrema=True)
        discoveries.append(r)
        clean &= background(block,r.candidates)
        indices,audit = proposal_bank(local,r)
        r.diagnostics.extend(audit)
        for i in indices:
            unit,c = r.units[i],r.coefficients[i]
            full = np.zeros((len(c),len(block.channel_ids)))
            full[:,ix] = c
            units.append(replace(unit,support_channel_ids=block.channel_ids,group_ids=groups))
            coeff.append(full)
    noise,n = fit_noise(block.voltage(),block.valid,clean)
    seeds = matched_seeds(block,units,coeff)
    result = refine(block,noise,units,coeff,seeds,hypotheses=4,iterations=16,backend='quadratic')
    return Ring(tuple(discoveries),noise,n,tuple(units),tuple(coeff),tuple(seeds),result)


def residual(block,fit):
    y = block.voltage()
    events = fit.refinement.events
    if not events:
        return y
    bank = {u.key:(u.baseline_amplitude_uv,c) for u,c in zip(fit.units,fit.coefficients,strict=True)}
    base,coeff = zip(*(bank[e.key] for e in events))
    prediction = render(block.clock,torch.tensor([e.sample_index for e in events]),
                        torch.tensor([e.fractional_offset for e in events],dtype=torch.float64),
                        torch.tensor([e.amplitude_rel for e in events],dtype=torch.float64),
                        torch.tensor(base,dtype=torch.float64),torch.from_numpy(np.stack(coeff)))
    return y-prediction[block.start:block.stop].numpy()
