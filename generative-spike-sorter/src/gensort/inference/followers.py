"""Experimental second-pass proposals for attenuated spikes after strong doublets."""
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.signal import find_peaks

from ..contracts import Event
from ..model import fit_coefficients
from ..objective import HISTORY
from .refine import refine


_SUPPORT = 8


def _pairs(events, start, rate):
    trains = defaultdict(list)
    for e in events:
        trains[e.unit_id].append(e.sample_index-start+e.fractional_offset)
    for key, times in trains.items():
        if len(times) < 4*_SUPPORT:
            continue
        delta = np.diff(times)
        lead = np.flatnonzero((delta >= .002*rate) & (delta <= .010*rate) & np.r_[True, delta[:-1] > .020*rate])
        if len(lead) >= 2*_SUPPORT:
            yield key, np.rint(np.asarray(times)[lead[:, None]+[0, 1]]).astype(int)


def _near_after(times, anchors, rate):
    j = np.searchsorted(anchors, times-.002*rate, side='right')-1
    return (j >= 0) & (times-anchors[j] <= .020*rate)


def _cosine(x, y):
    denom = np.linalg.norm(x)*np.linalg.norm(y)
    return float((x*y).sum()/denom) if denom else 0.


def _screen(x, pairs, occupied, rate, guard, shifts, counts):
    mid = len(x)//2
    lag = np.arange(-round(.0004*rate), round(.0004*rate)+1)
    clean = (pairs[:, 0] > guard) & (pairs[:, 1] < len(x)-guard)
    pairs = pairs[clean & ((pairs[:, 1]+guard < mid) | (pairs[:, 0]-guard >= mid))]
    if len(pairs) < 2*_SUPPORT:
        return
    leader = np.median(x[pairs[:, 0, None]+lag], axis=0)
    strength = abs(leader).max(axis=0)
    core = np.argsort(-strength, kind='stable')[:4]
    contact = core[0]
    polarity = np.sign(leader[abs(leader[:, contact]).argmax(), contact])
    signal = polarity*x[:, contact]
    offsets = np.arange(-round(.0002*rate), round(.0002*rate)+1)
    aligned = pairs + offsets[signal[pairs[:, :, None]+offsets].argmax(axis=2)]
    a, b = aligned[(signal[aligned] >= 7.).all(axis=1)].T
    for mask in (b < mid, b >= mid):
        if mask.sum() < _SUPPORT or np.median(signal[b[mask]]/signal[a[mask]]) >= 1.:
            return
    # Match the primary detector: a shoulder cannot vote with its own crest.
    peaks, _ = find_peaks(signal, height=(5., .75*np.median(signal[a])), distance=3)
    # Separate likelihood windows from all fitted events, not just this unit.
    left = np.searchsorted(occupied, peaks-guard)
    right = np.searchsorted(occupied, peaks+guard, side='right')
    peaks = peaks[(left == right) & (peaks > guard) & (peaks < len(x)-guard) & (abs(peaks-mid) > guard)]
    if not len(peaks):
        return
    shape = np.median(x[(a[:, None]+lag)[:, :, None], core], axis=0)
    windows = x[(peaks[:, None]+lag)[:, :, None], core]
    dot = np.einsum('ntc,tc->n', windows, shape)
    good = dot >= .70*np.linalg.norm(shape)*np.linalg.norm(windows, axis=(1, 2))
    peaks = peaks[good]
    # Null trials move only the history windows. Use the same physical peaks,
    # bank and isolation mask, and count a shared peak once across all trains.
    for shift, hits in zip(shifts, counts, strict=True):
        at = (peaks-shift) % len(x)
        hits.update(peaks[_near_after(at, b, rate)])
    forward = _near_after(peaks, b, rate)
    reverse = _near_after(-peaks, -a[::-1], rate)
    folds = []
    for mask in (peaks < mid, peaks >= mid):
        times = peaks[forward & mask]
        if len(times) < max(_SUPPORT, 3*int((reverse & mask).sum())):
            return
        folds.append(times)
    return core, folds


def _templates(x, scale, core, folds, half):
    # Only the supported contacts enter the fit. Taper the ends to avoid
    # discontinuities at the edges of the finite spline support.
    lag = np.arange(-half, half+1)
    waves = [np.median(x[(t[:, None]+lag)[:, :, None], core], axis=0) for t in folds]
    if _cosine(*waves) < .85:
        return
    for wave in waves:
        nodes = np.zeros((len(lag), len(scale)))
        nodes[:, core] = wave*scale[core]*np.hanning(len(lag))[:, None]
        norm = float(np.linalg.norm(nodes))
        yield norm, fit_coefficients(nodes/norm)


def extend(block, fit, *, shifts=(0,)):
    """One read-only pass over a production fit. New calls never become anchors."""
    rate = block.clock.rate_hz
    events = fit.refinement.events
    pairs = list(_pairs(events, block.start, rate))
    support = {}
    report = dict(anchors=len(pairs), support=support, peaks=[0]*len(shifts), proposed=0, accepted=0)
    if not pairs:
        return fit, report
    counts = [set() for _ in shifts]
    x = block.voltage()
    x -= np.median(x, axis=1, keepdims=True)
    scale = np.median(abs(x), axis=0)/.67448975
    if np.any(scale <= 0):
        return fit, report
    x /= scale
    bank = {u.unit_id: u for u in fit.units}
    half = len(fit.coefficients[0])//2
    guard = 2*(half+3)+HISTORY+1
    occupied = np.array([e.sample_index-block.start+e.fractional_offset for e in events])
    candidates = []
    for key, times in pairs:
        result = _screen(x, times, occupied, rate, guard, shifts, counts)
        if result is None:
            continue
        core, folds = result
        templates = list(_templates(x, scale, core, folds, half))
        if templates:
            support[key] = list(map(len, folds))
            candidates.append((-sum(map(len, folds)), key, folds, templates))
    report['peaks'] = list(map(len, counts))
    if not candidates:
        return fit, report
    # Give the most replicated train first claim. Each new component is a
    # singleton, so the existing likelihood and null penalty stay unchanged.
    claimed = np.zeros(len(block.raw), bool)
    del x
    units, coeff, seeds = [], [], []
    for _, key, folds, templates in sorted(candidates):
        for fold, times in enumerate(folds):
            norm, c = templates[1-fold]
            before = len(seeds)
            version = f'follower-{1-fold}'
            unit = replace(bank[key], template_version=version, baseline_amplitude_uv=norm,
                           calibration_record_id=f'{bank[key].calibration_record_id}:{version}')
            for t in times:
                if claimed[t]:
                    continue
                claimed[t-guard:t+guard+1] = True
                i = int(t)+block.start
                seeds.append(Event(event_id=f'{block.clock.segment_id}:follower:{i}', unit_id=key,
                                   template_version=version, sample_index=i, fractional_offset=0.,
                                   segment_id=block.clock.segment_id, clock_id=block.clock.clock_id,
                                   time_seconds=block.clock.seconds(i), amplitude_rel=1., status='provisional'))
            if len(seeds) > before:
                units.append(unit)
                coeff.append(c)
    extra = refine(block, fit.noise, units, coeff, seeds, backend='quadratic', hypotheses=4, iterations=16)
    report.update(proposed=len(seeds), accepted=len(extra.events))
    def ordered(items):
        return tuple(sorted(items, key=lambda e: (e.sample_index+e.fractional_offset, e.event_id)))
    result = replace(fit.refinement, events=ordered(events+extra.events),
                     rejected=fit.refinement.rejected+extra.rejected, trace=fit.refinement.trace+extra.trace)
    return replace(fit, units=fit.units+tuple(units), coefficients=fit.coefficients+tuple(coeff),
                   seeds=ordered(fit.seeds+tuple(seeds)), refinement=result), report
