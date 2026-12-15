"""Offline spike-band analysis of a complete synchronized, regular segment."""
from dataclasses import dataclass,replace
import numpy as np
import torch
from scipy.signal import butter,sosfiltfilt,resample_poly

from . import discover
from . import cross_time
from .explicit import background
from .footprint import split_footprints
from .transient import contrasts
from .proposal_bank import broad_candidates, collision_pairs, proposal_bank
from .refine import refine
from .transfer import _score_proposals, integer_kernel, matched_seeds
from ..contracts import Block,Clock,Event,Unit
from ..model import fit_coefficients, render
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


def _extend(block, r, parent_key, unit, coeff, ix, voltage, scale):
    """Screen off-core contacts without moving the trigger or assigning identity.

    Predict each half's snippets using the other half's median. Require
    positive savings in both directions plus the same per-parameter BIC
    charge as discovery. Never let a snippet straddle the split.
    """
    times = np.asarray([e.sample_index-block.start for e in r.events if e.key==parent_key])
    h = len(coeff)//2
    split = len(voltage)//2
    left,right = times[times+h<split],times[times-h>=split]
    outside = np.ones(voltage.shape[1],bool)
    outside[ix] = False
    audit = dict(kind='cross_support',parent=unit.unit_id,early=len(left),late=len(right),added=[])
    r.diagnostics.append(audit)
    if min(len(left),len(right))<8:
        return unit,coeff
    offsets = np.arange(-h,h+1)
    a,b = (voltage[t[:,None]+offsets] for t in (left,right))
    ma,mb = np.median(a,axis=0),np.median(b,axis=0)
    def gain(x,w):
        return len(x)*np.sum((x.mean(axis=0)-.5*w)*w,axis=0)
    early,late = gain(a,mb),gain(b,ma)
    cost = .5*len(coeff)*np.log(len(left)+len(right))*scale**2
    add = outside & (early>0) & (late>0) & (early+late>cost)
    if not add.any():
        return unit,coeff
    audit['added'] = [block.channel_ids[i] for i in np.flatnonzero(add)]
    wave = integer_kernel(unit,coeff)[1:-1]
    wave[:,add] = np.median(voltage[(times[:,None]+offsets)[:,:,None],np.flatnonzero(add)],axis=0)
    # The physical core waveform at gain one is unchanged by the gauge change.
    norm = float(np.linalg.norm(wave))
    return replace(unit,baseline_amplitude_uv=norm,template_version='cross-support-1',
                   calibration_record_id=unit.calibration_record_id+':extended_l2'),fit_coefficients(wave/norm)


def _representatives(block, discoveries, units, coeff):
    """Keep a fixed proposal origin when overlapping windows repeatedly agree.

    Compare only at zero shift. No transitive closure: each alias must
    agree directly with its representative. Keep the P1 records intact.
    """
    times = {u.unit_id:[] for u in units}
    owners = {}
    for r in discoveries:
        for e in r.events:
            if e.unit_id in times:
                times[e.unit_id].append(e.sample_index)
                owners[e.unit_id] = r
    mid = block.start+len(block.raw)//2
    def halves(t):
        j = np.searchsorted(t,mid)
        return set(t[:j]),set(t[j:])
    support = [halves(times[u.unit_id]) for u in units]
    keep = {}
    for i in sorted(range(len(units)),key=lambda i:(-len(times[units[i].unit_id]),units[i].key)):
        u = units[i]
        wave = integer_kernel(u,coeff[i])[1:-1]/u.baseline_amplitude_uv
        for j,other in keep.items():
            peer = units[j]
            if owners[u.unit_id] is owners[peer.unit_id]:
                continue
            cosine = float(np.sum(other*wave))
            if cosine<.95:
                continue
            if all(min(len(a),len(b))>=8 and 2*len(a&b)>max(len(a),len(b))
                   for a,b in zip(support[i],support[j])):
                owners[u.unit_id].diagnostics.append(dict(kind='shared_proposal_origin',
                    parent=u.unit_id,representative=peer.unit_id,cosine=cosine,identity='unresolved'))
                break
        else:
            keep[i] = wave
    indices = sorted(keep)
    return [units[i] for i in indices],[coeff[i] for i in indices]


def _broad_bank(block, discoveries, groups, units, coeff):
    """Register full-probe proposals with their triggering group, before pursuit."""
    half = len(coeff[0])//2 if coeff else int(np.ceil(.001*block.clock.rate_hz))
    for r, group, label, sign, ticks, wave in broad_candidates(block, discoveries, half):
        clock = block.clock
        key = f'{clock.segment_id}:{group}:broad:{label}:{sign}'
        norm = float(np.linalg.norm(wave))
        unit = Unit(unit_id=key, template_version='broad-support-1',
                    baseline_amplitude_uv=norm, baseline_status='estimated',
                    reference_grid_id=f'measured_uv:{clock.rate_hz}Hz:lags={-half}:{half}:no_motion',
                    calibration_record_id=f'{key}:{block.start}:{block.stop}:rank_two_l2',
                    support_channel_ids=block.channel_ids, group_ids=groups)
        shape = fit_coefficients(wave/norm)
        units.append(unit)
        coeff.append(shape)
        r.units.append(unit)
        r.coefficients.append(shape)
        for tick in ticks:
            t = int(tick)+block.start
            r.events.append(Event(unit_id=key, template_version=unit.template_version,
                                  event_id=f'{key}:{t}', segment_id=clock.segment_id,
                                  clock_id=clock.clock_id, sample_index=t, fractional_offset=0.,
                                  time_seconds=clock.seconds(t), amplitude_rel=1., status='provisional'))


def _ring_bank(block, neighborhood):
    """Fit the dictionary and joint noise without matching or refinement."""
    units,coeff,discoveries = [],[],[]
    clean = np.ones(len(block.raw),bool)
    groups = tuple(dict.fromkeys(block.group_ids))
    view = block
    if neighborhood not in ('local','contrast','overlap'):
        raise ValueError('unknown proposal neighborhood')
    if neighborhood!='local':
        if len(groups)<2 or not block.valid.all() or block.operator_id!='measured_uv':
            raise ValueError('contrast requires complete multi-group voltage')
        v = block.voltage()
        v -= np.median(v,axis=1,keepdims=True)
        v -= np.median(v,axis=0)
        if neighborhood=='overlap':
            scale = np.median(abs(v),axis=0)/.67448975
        view = replace(block,raw=v,gain_uv=(1.,)*v.shape[1],offset_uv=(0.,)*v.shape[1])
    for group in groups:
        ix = [i for i,g in enumerate(block.group_ids) if g==group]
        local = replace(view,raw=view.raw[:,ix],valid=view.valid[:,ix],group_ids=(group,)*len(ix),
                        channel_ids=tuple(block.channel_ids[i] for i in ix),
                        gain_uv=tuple(view.gain_uv[i] for i in ix),offset_uv=tuple(view.offset_uv[i] for i in ix))
        r = discover(local,align_extrema=True)
        if neighborhood!='local':
            r.flags.append('common_median_proposals_v1')
        discoveries.append(r)
        clean &= background(block,r.candidates)
        indices,audit = proposal_bank(local,r)
        r.diagnostics.extend(audit)
        for i in indices:
            unit,c = r.units[i],r.coefficients[i]
            full = np.zeros((len(c),len(block.channel_ids)))
            full[:,ix] = c
            if neighborhood!='local':
                unit = replace(unit,template_version='common-median-1',
                               calibration_record_id=unit.calibration_record_id+':common_median')
            if neighborhood=='overlap':
                unit,full = _extend(block,r,r.units[i].key,unit,full,ix,v,scale)
            units.append(replace(unit,support_channel_ids=block.channel_ids,group_ids=groups))
            coeff.append(full)
    if neighborhood=='overlap':
        _broad_bank(block, discoveries, groups, units, coeff)
        units,coeff = _representatives(block,discoveries,units,coeff)
    noise,n = fit_noise(block.voltage(),block.valid,clean)
    return discoveries,noise,n,units,coeff


def _local_partners(block, discoveries, units, coeff, noise, seeds, pairs, calibration=None):
    """Reserve a missing centered partner, never a new standalone detection."""
    present = {(e.key,e.sample_index) for e in seeds}
    anchors = []
    for e in seeds:
        if e.key not in pairs:
            continue
        (a,lag),(b,_) = pairs[e.key]
        t = e.sample_index
        # A seed can move one sample. Do not duplicate overlapping ranges.
        if (any((a,t+lag+j) in present for j in (-1,0,1))
                and not any((b,t+j) in present for j in range(-2,3))):
            anchors.append(e)
    if not anchors:
        return {}

    # Marginal AR innovations use only the originating contacts, before
    # any nuisance contrast. Never use these scores for model selection.
    needed = {key for e in anchors for key,_ in pairs[e.key]}
    peaks = {}
    for group,d in zip(dict.fromkeys(block.group_ids),discoveries,strict=True):
        owned = {u.unit_id for u in d.units}
        bank = [(u,c) for u,c in zip(units,coeff,strict=True) if u.key in needed and u.unit_id in owned]
        if not bank:
            continue
        ix = np.flatnonzero(np.asarray(block.group_ids)==group)
        marginal = replace(noise, coordinates=noise.coordinates[ix], phi=noise.phi[ix],
                           covariance=noise.covariance[np.ix_(ix,ix)])
        for _,t,u,_,amp in _score_proposals(block,*zip(*bank),7.,'reference',marginal,calibration):
            peaks[u.key,t+block.start] = amp

    def peak(key,t):
        return next((j for j in range(t-1,t+2) if (key,j) in peaks),None)
    partners = {}
    for e in anchors:
        (a,lag),(b,_) = pairs[e.key]
        left,right = peak(a,e.sample_index+lag),peak(b,e.sample_index)
        if left is None or right is None or (left-right)*lag<=0 or abs(left-right-lag)>1:
            continue
        # Keep the compound's clock and support. Both centers can move
        # within the same +/-1 bound as the original full-ring seeds.
        partners[e.event_id] = replace(e,event_id=e.event_id+':local',unit_id=b[0],
                                       template_version=b[1],amplitude_rel=peaks[b,right])
    return partners


def sort_ring(block, *, innovation=False, neighborhood='local', sparse=False,
              shared_transient=False, spatial_split=False, compete=False, local_pairs=False,
              varying_cross=False):
    """Local unknown dictionaries, joint AR covariance and collision hypotheses.

    Contrast and overlap use a common-median proposal view on multi-group
    recordings. Only overlap extends support. Shared-transient competition
    preserves the raw proposals but profiles a common voltage in all fits.
    With spatial_split, name provisional strata of the same parent waveform.
    Competition also tests replicated shape modes and contested identities.
    With compete=True, also test supported local pairs against extended atoms.
    With local_pairs=True, require independent peaks to restore a missing partner.
    With varying_cross=True, re-score a frozen beam with isolated-spike
    estimates of the dominant remote contact. Requires measured coordinates.
    """
    if compete and (neighborhood!='overlap' or not sparse):
        raise ValueError('collision competition requires sparse overlap proposals')
    if local_pairs and not (compete and innovation):
        raise ValueError('local pairs require innovation matching and collision competition')
    if varying_cross and (not compete or shared_transient):
        raise ValueError('varying cross support requires competition in measured coordinates')
    discoveries,noise,n,units,coeff = _ring_bank(block,neighborhood)
    pairs = collision_pairs(block,discoveries,units,coeff) if compete else None
    seeds = matched_seeds(block,units,coeff,noise=noise if innovation else None)
    partners = _local_partners(block,discoveries,units,coeff,noise,seeds,pairs) if local_pairs and pairs else {}
    if partners:
        seeds.extend(partners.values())
        seeds.sort(key=lambda e:(e.sample_index,e.key))
    if shared_transient:
        clean = np.ones(len(block.raw), bool)
        for r in discoveries:
            clean &= background(block, r.candidates)
        noise,n = fit_noise(block.voltage(), block.valid, clean, coordinates=contrasts(len(block.channel_ids)))
    result = refine(block,noise,units,coeff,seeds,hypotheses=4,iterations=16,backend='quadratic',
                    sparse=sparse, shared_transient=shared_transient, pairs=pairs,
                    reserved={e.event_id:anchor for anchor,e in partners.items()})
    if varying_cross and pairs:
        curves,used = cross_time.estimate(block,discoveries,units,coeff,pairs,result.events)
        result = cross_time.rescore(block,noise,units,coeff,seeds,result,pairs,curves,used)
    if spatial_split:
        result = split_footprints(block, discoveries, units, coeff, result, waveform=compete)
    return Ring(tuple(discoveries),noise,n,tuple(units),tuple(coeff),tuple(seeds),result)


def production(block, *, shared_transient=False, varying_cross=False):
    """Explicit CPU preset. A single group has no cross-support observations."""
    multi = len(set(block.group_ids)) > 1
    return sort_ring(block, innovation=multi, neighborhood='overlap' if multi else 'local',
                     sparse=multi, spatial_split=multi, compete=multi, local_pairs=multi,
                     shared_transient=shared_transient,varying_cross=multi and varying_cross)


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
