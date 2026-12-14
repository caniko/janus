"""Bounded temporal changes of a delayed pair's remote contact, not probe motion."""
from dataclasses import replace

import numpy as np
from scipy.linalg import solve_banded

from ..objective import HISTORY
from . import MIN_SUPPORT
from .refine import refine
from .transfer import integer_kernel


def _curve(t, ratio, duration):
    """Linear spline of remote/core gains on a seconds clock, with no free event terms."""
    # Five-second knots. The integrated squared slope of each linear segment
    # is the squared adjacent gain difference divided by the knot spacing.
    if duration<10 or len(t)<2*MIN_SUPPORT:
        return None
    # Coarsen on support alone, never on a fit or an evaluation score.
    count = min(round(duration/5),len(t)//8)
    while count>=2:
        step = duration/count
        bins = np.minimum((t/step).astype(int), count-1)
        if np.bincount(bins,minlength=count).min()>=8:
            break
        count //= 2
    else:
        return None
    x = (np.arange(count)+.5)*step

    def estimate(train):
        n = np.bincount(bins[train],minlength=count)
        medians = [np.median(part) for part in np.split(ratio[train],np.cumsum(n[:-1]))]
        # Smooth with one second of derivative regularization, and shrink
        # toward the calibrated waveform (two observations per knot).
        band = np.full((3,count),-1/step)
        band[1] = n+2.+2/step
        band[1,[0,-1]] -= 1/step
        return solve_banded((1,1),band,n*medians+2.)

    # Each entire snippet belongs to one fold. Beat both the stationary
    # waveform and a constant recalibration on the other isolated pulses.
    gains = []
    even = np.arange(len(t))%2==0
    for train in (even,~even):
        y = ratio[~train]
        pred = np.interp(t[~train],x,estimate(train))
        constant = np.median(ratio[train])
        null = min(np.sum((y-1)**2),np.sum((y-constant)**2))
        if null<=0:
            return None
        gains.append(float(.5*len(y)*np.log(null/max(np.sum((y-pred)**2),1e-12))))
    charge = .5*count*np.log(len(t))
    if min(gains)<=0 or sum(gains)<=charge:
        return None
    return x,estimate(np.ones(len(t),bool)),gains,float(charge)


def estimate(block, discoveries, units, coeff, pairs, events):
    """Calibrate only on isolated, centered primitive wins before spatial splitting."""
    origins = {key for pair in pairs.values() for key,_ in pair}
    if not origins or not events:
        return {},set()
    fs = block.clock.rate_hz
    owners = {u.unit_id:(g,d) for g,d in zip(dict.fromkeys(block.group_ids),discoveries,strict=True)
              for u in d.units}
    centers = np.array([e.sample_index-block.start for e in events])
    guard = 2*(len(coeff[0])//2+3)+HISTORY
    close = np.diff(centers)<=guard
    alone = ~(np.r_[False,close] | np.r_[close,False])
    alone &= (centers>=guard) & (centers<len(block.raw)-guard)
    isolated = {key:[] for key in origins}
    for i in np.flatnonzero(alone):
        key = events[i].key
        if key in isolated:
            isolated[key].append(i)
    curves,used = {},set()
    for unit,c in zip(units,coeff,strict=True):
        if unit.key not in origins or unit.template_version!='cross-support-1':
            continue
        group,owner = owners[unit.unit_id]
        remote = np.asarray(block.group_ids)!=group
        wave = integer_kernel(unit,c)[1:-1]
        peak = abs(wave[len(wave)//2])
        a = int(np.argmax(np.where(remote,-1.,peak)))
        b = int(np.argmax(np.where(remote,peak,-1.)))
        if not peak[b] or not peak[a]:
            continue
        idx = np.asarray(isolated[unit.key],dtype=int)
        audit: dict = dict(kind='cross_time',parent=unit.unit_id,channel=block.channel_ids[b],
                           isolated=len(idx),status='fixed')
        owner.diagnostics.append(audit)
        if len(idx)<2*MIN_SUPPORT:
            continue
        # Project both contacts on the same core lobe. Their ratio cancels
        # event amplitude and most phase dependence. Do not align a second peak.
        radius = min(3,len(wave)//2)
        offsets = np.arange(-radius,radius+1)
        core = wave[len(wave)//2+offsets,a]
        cross = wave[len(wave)//2+offsets,b]
        scale = (core@cross)/(core@core)
        if abs(scale)<.1:
            continue
        channels = np.array([a,b])
        y = block.raw[(centers[idx,None]+offsets)[:,:,None],channels].astype(float,copy=False)
        y *= np.asarray(block.gain_uv)[channels]
        y += np.asarray(block.offset_uv)[channels]
        main,other = (core@y).T
        ok = (main>.25*(core@core)) & (abs(other)<main)
        ok &= (abs(abs(y).argmax(axis=1)-radius)<=1).all(axis=1)
        idx = idx[ok]
        ratio = np.clip(other[ok]/(scale*main[ok]),.25,2.)
        audit['centered'] = len(idx)
        fit = _curve(centers[idx]/fs,ratio,len(block.raw)/fs)
        if fit is None:
            continue
        knots,gain,cv,charge = fit
        curves[unit.key] = b,knots,gain
        used.update(events[i].event_id for i in idx)
        audit.update(status='supported',knots_s=knots.tolist(),gain=gain.tolist(),
                     cross_gain=cv,charge=charge)
    return curves,used


def _variant(unit,coeff,channel,percent):
    """Keep the original core voltage at gain one and re-establish unit L2."""
    shape = coeff.copy()
    shape[:,channel] *= percent/100
    norm = float(np.linalg.norm(integer_kernel(unit,shape)[1:-1]))
    version = f'{unit.template_version}:cross-time:{channel}:{percent}'
    shape *= unit.baseline_amplitude_uv/norm
    return replace(unit,template_version=version,baseline_amplitude_uv=norm,
                   calibration_record_id=f'{unit.calibration_record_id}:{version}'),shape


def rescore(block, noise, units, coeff, seeds, result, pairs, curves, used):
    """Re-fit scored subsets only. Never reuse a calibration component as a test."""
    if not curves:
        return result
    bank = {u.key:(u,c) for u,c in zip(units,coeff,strict=True)}
    keys = [{k for k,_ in pair} for pair in pairs.values() if any(k in curves for k,_ in pair)]
    by_id = {e.event_id:e for e in seeds}
    variants, frozen = {},{}
    replay = []
    for row in result.trace:
        if not used.isdisjoint(row['ids']) or row.get('flags'):
            continue
        if not any(pair.issubset(by_id[i].key for i in a['ids'])
                   for a in row.get('alternatives',()) for pair in keys):
            continue
        group = []
        changed = False
        for i in row['ids']:
            event = by_id[i]
            if event.key in curves:
                channel,t,g = curves[event.key]
                seconds = (event.sample_index-block.start)/block.clock.rate_hz
                # Quantize only the interpolated gain, not the event time.
                percent = round(100*float(np.interp(seconds,t,g)))
                if percent!=100:
                    key = event.key,percent
                    if key not in variants:
                        u,c = _variant(*bank[event.key],channel,percent)
                        variants[key] = u.template_version
                        units.append(u)
                        coeff.append(c)
                    event = replace(event,template_version=variants[key])
                    changed = True
            group.append(event)
        if changed:
            frozen.update(dict.fromkeys(row['ids'],row))
            replay.extend(group)
    if not replay:
        return result
    trial = refine(block,noise,units,coeff,replay,iterations=16,backend='quadratic',_frozen=frozen)
    rows = {r['ids'][0]:r for r in trial.trace}
    for i,r in rows.items():
        r['cross_time'] = True
        r['static_loss'] = frozen[i]['after']
    kept = [e for e in result.events if e.event_id not in frozen]
    kept.extend(trial.events)
    kept.sort(key=lambda e:(e.sample_index+e.fractional_offset,e.event_id))
    selected = {e.event_id for e in kept}
    return replace(result,events=tuple(kept),rejected=tuple(e for e in seeds if e.event_id not in selected),
                   trace=tuple(rows.get(r['ids'][0],r) for r in result.trace))
