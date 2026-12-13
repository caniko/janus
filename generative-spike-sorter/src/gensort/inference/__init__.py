"""Blind, local proposals. Not an overlap solver or a calibrated identity model."""
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..contracts import Block, Event, Unit
from .native import BACKEND, THREADS

LIMIT = 20_000
MIN_SUPPORT = 20


def cluster(rows, keys):
    """Return canonical time order (not caller order); never deduplicate or jitter rows."""
    if (rows.ndim != 2 or not rows.shape[1] or rows.dtype != np.float64 or len(keys) != len(rows)
            or len(set(keys)) != len(keys) or not np.isfinite(rows).all()):
        raise ValueError('invalid snippet matrix or stable keys')
    if len(rows) < MIN_SUPPORT:
        return {'status': 'low_support'}
    order = sorted(range(len(keys)), key=keys.__getitem__)
    if len(order) > LIMIT:
        order = [order[i] for i in np.linspace(0, len(order)-1, LIMIT, dtype=int)]
    with tempfile.TemporaryDirectory() as d:
        source, out = Path(d)/'rows.npy', Path(d)/'result.npz'
        # A Fortran view changes NumPy's reduction order even for identical rows.
        ordered = len(order) == len(rows) and all(i == j for i, j in enumerate(order))
        np.save(source, np.ascontiguousarray(rows) if ordered else rows[order])
        try:
            proc = subprocess.run([sys.executable, str(Path(__file__).with_name('native.py')), source, out],
                                  env=os.environ | THREADS, capture_output=True, timeout=15, check=False)
        except subprocess.TimeoutExpired:
            return {'status': 'unsupported_initializer', 'reason': 'native timeout'}
        if proc.returncode or proc.stdout or proc.stderr or not out.exists():
            detail = (proc.stdout + proc.stderr).decode(errors='replace')[-1000:]
            return {'status': 'unsupported_initializer', 'reason': f'{proc.returncode}: {detail}'}
        with np.load(out, allow_pickle=False) as data:
            result = dict(data)
        result['status'] = str(result['status'])
        if result['status'] == 'duplicate_scores':
            result.update(status='unsupported_initializer', reason='duplicate_scores')
        result['keys'] = np.asarray([keys[i] for i in order])
        return result


@dataclass
class Result:
    status: str
    initializer_id: str = BACKEND
    score_type: str = 'uncalibrated_proposal'
    candidates: list = field(default_factory=list)
    noise: dict = field(default_factory=dict)
    transform: dict = field(default_factory=dict)
    units: list = field(default_factory=list)
    events: list = field(default_factory=list)
    coefficients: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    flags: list = field(default_factory=list)


def _noise(y, valid, h):
    """One development block. Complete-case, spike-excluded robust AR(1) then shrinkage."""
    if valid.sum() < max(64, 4*y.shape[1]):
        return None
    center = np.median(y[valid], axis=0)
    z = np.zeros_like(y)
    z[valid] = y[valid]-center
    scale = np.median(abs(z[valid]), axis=0)/.67448975
    if np.any(scale <= 1e-9):
        return None
    reject = (abs(z) > 5*scale).any(axis=1)
    history = valid.copy()
    history[0] = False
    history[1:] &= valid[:-1]
    counts = []
    for iteration in range(2):
        background = valid & ~maximum_filter1d(reject, 2*h+1, mode='constant')
        good = np.flatnonzero(background[1:] & background[:-1])+1
        counts.append(len(good))
        if len(good) < max(64, 4*y.shape[1]):
            return None
        prev = z[good-1]
        denom = (prev*prev).sum(axis=0)
        if np.any(denom == 0):
            return None
        ar = np.clip((prev*z[good]).sum(axis=0)/denom, -.95, .95)
        innovation = np.zeros_like(z)
        innovation[1:] = z[1:]-z[:-1]*ar
        innovation[~history] = 0
        cov = innovation[good].T @ innovation[good]/len(good)
        if np.any(cov.diagonal() <= 1e-18):
            return None
        cov = .9*cov + .1*np.diag(cov.diagonal())
        score = innovation/np.sqrt(cov.diagonal())
        if iteration == 0:
            reject |= (abs(score) > 5).any(axis=1)
    return dict(center=center, scale=scale, ar=ar, covariance=cov, background_counts=counts), z, score, innovation


def _detect(score, valid, h, block):
    peaks = abs(score)
    at, channels = np.nonzero((peaks[1:-1] >= 5.) & (peaks[1:-1] > peaks[:-2])
                              & (peaks[1:-1] >= peaks[2:]))
    candidates = []
    radius = ceil(h*.3)
    for i, c in zip(at+1, channels):
        t = int(i)
        state = 'eligible'
        if t < h+2 or t+h+2 >= len(valid) or not valid[t-h-2:t+h+3].all():
            state = 'incomplete_support'
        # Only a weak simultaneous same-sign footprint is redundant. Keep both origins.
        elif peaks[t,c] < .6*peaks[t].max() and score[t,c]*score[t,peaks[t].argmax()] > 0:
            state = 'secondary_contact'
        else:
            # A shoulder on the same contact is not another training example.
            # Crossing half-threshold or changing polarity starts a new excursion.
            for step in (-1, 1):
                for d in range(1, radius+1):
                    j = t+step*d
                    if score[j,c]*np.sign(score[t,c]) < 2.5:
                        break
                    if peaks[j,c] > peaks[t,c] or (j < t and peaks[j,c] == peaks[t,c]):
                        state = 'same_excursion'
                        break
        candidates.append(dict(sample_index=t+block.start, segment_id=block.clock.segment_id,
                               channel_id=block.channel_ids[c], signed_z=float(score[t,c]), status=state))
    return candidates


def discover(block: Block, *, shared_windows=False, align_extrema=False) -> Result:
    """One group/regular segment. Entire provided block is unsupervised development voltage."""
    from ..model import fit_coefficients
    if block.operator_id != 'measured_uv' or block.clock.rate_hz is None or len(set(block.group_ids)) != 1:
        raise ValueError('requires a single regular measured-voltage group')
    fs = block.clock.rate_hz
    h = ceil(fs*.001)
    result = Result('insufficient_support')
    valid = block.valid.all(axis=1)
    if len(valid) < 2*h+5:
        return result
    prepared = _noise(block.voltage(), valid, h)
    if prepared is None:
        return result
    result.noise, voltage, score, innovation = prepared
    result.candidates = _detect(score, valid, h, block)
    eligible = [i for i, x in enumerate(result.candidates) if x['status'] == 'eligible']
    if align_extrema:
        # An innovation peak can be a rebound. Anchor on the triggering
        # contact, not the largest channel of a potentially colliding pair.
        result.flags.append('local_voltage_extremum_v1')
        radius = h//2
        for i in eligible:
            trigger = result.candidates[i]
            t = trigger['sample_index']-block.start
            c = block.channel_ids.index(trigger['channel_id'])
            peak = t-radius+int(np.argmax(abs(voltage[t-radius:t+radius+1,c])))
            trigger['trigger_index'] = trigger['sample_index']
            if peak<h+2 or peak+h+2>=len(valid) or not valid[peak-h-2:peak+h+3].all():
                trigger['status'] = 'incomplete_support'
            else:
                trigger['sample_index'] = block.start+peak
        result.candidates.sort(key=lambda x:(x['sample_index'],x['channel_id']))
        eligible = [i for i,x in enumerate(result.candidates) if x['status']=='eligible']
    if shared_windows or align_extrema:
        # A training observation is a complete multichannel window, not a
        # contact. Retain every trigger, including simultaneous rival origins.
        result.flags.append('one_window_per_center_v1')
        windows = {}
        for i in eligible:
            trigger = result.candidates[i]
            representative = windows.setdefault(trigger['sample_index'], i)
            if representative != i:
                trigger.update(status='coincident_trigger', window_candidate=representative)
        eligible = list(windows.values())
    if len(eligible) < MIN_SUPPORT:
        for i in eligible:
            result.candidates[i]['status'] = 'low_support'
        result.status = 'low_support' if eligible else 'no_eligible_candidates'
        return result
    if len(eligible) > LIMIT:
        result.flags.append('snippet_budget_exhausted')
        for i in eligible:
            result.candidates[i]['status'] = 'outside_budget'
        eligible = [eligible[i] for i in np.linspace(0, len(eligible)-1, LIMIT, dtype=int)]
    centers = np.array([result.candidates[i]['sample_index']-block.start for i in eligible])
    indices = centers[:,None]+np.arange(-h,h+1)
    white = np.linalg.solve(np.linalg.cholesky(result.noise['covariance']), innovation.T).T
    rows = white[indices].transpose(0,2,1).reshape(len(eligible), -1)
    result.transform = cluster(rows, eligible)
    result.status = result.transform['status']
    for i in eligible:
        result.candidates[i]['status'] = 'unassigned' if result.status == 'clustered' else result.status
    if result.status != 'clustered':
        return result
    labels = result.transform['labels']
    for k in np.unique(labels):
        member = np.flatnonzero(labels == k)
        diagnostic = dict(label=int(k), support=len(member), decision='low_support')
        result.diagnostics.append(diagnostic)
        for j in member:
            result.candidates[eligible[j]]['cluster'] = int(k)
        if len(member) < MIN_SUPPORT:
            continue
        snippets = voltage[indices[member]]
        a, b = (s.mean(axis=0) for s in (snippets[::2], snippets[1::2]))
        norm = np.linalg.norm(a)*np.linalg.norm(b)
        similarity = float(np.sum(a*b)/norm) if norm else 0.
        # Sparse collisions bias the mean toward a composite dictionary atom.
        waveform = np.median(snippets,axis=0) if align_extrema else snippets.mean(axis=0)
        scale = result.noise['scale']
        # Fixed diagonal, zero-variation model vs. no-event on the same snippets.
        gain = .5*len(member)*np.sum((waveform/scale)**2)
        penalty = .5*waveform.size*np.log(len(member)) + 12*len(member)
        diagnostic.update(stability=similarity, gain=float(gain), penalty=float(penalty))
        if similarity < .85 or gain <= penalty:
            diagnostic['decision'] = 'unstable_or_null'
            continue
        shape = waveform/np.linalg.norm(waveform)
        amplitudes = np.einsum('ntc,tc->n', snippets, shape)
        positive = amplitudes > 0
        if positive.sum() < MIN_SUPPORT:
            continue
        baseline = float(np.exp(np.median(np.log(amplitudes[positive]))))
        rel = amplitudes/baseline
        keep = (rel >= .25) & (rel <= 4.)
        if keep.sum() < MIN_SUPPORT:
            continue
        diagnostic['decision'] = 'provisional'
        uid = f'{block.clock.segment_id}:{block.group_ids[0]}:{k}'
        unit = Unit(unit_id=uid, template_version='initial-1', baseline_amplitude_uv=baseline,
                    reference_grid_id=f'measured_uv:{fs}Hz:lags={-h}:{h}:no_motion',
                    baseline_status='estimated', calibration_record_id=f'{uid}:{block.start}:{block.stop}:positive_projection',
                    support_channel_ids=block.channel_ids, group_ids=(block.group_ids[0],))
        result.units.append(unit)
        result.coefficients.append(fit_coefficients(shape))
        for j, r, ok in zip(member, rel, keep):
            candidate = result.candidates[eligible[j]]
            if not ok:
                candidate['status'] = 'outside_amplitude_bounds'
                continue
            t = candidate['sample_index']
            candidate.update(status='provisional', event_id=f'{uid}:{t}:{candidate["channel_id"]}')
            result.events.append(Event(event_id=candidate['event_id'], unit_id=uid, template_version='initial-1',
                                       segment_id=block.clock.segment_id, clock_id=block.clock.clock_id,
                                       sample_index=t, fractional_offset=0., time_seconds=block.clock.seconds(t),
                                       amplitude_rel=float(r), status='provisional'))
    result.events.sort(key=lambda e: (e.sample_index, e.event_id))
    result.status = 'provisional' if result.units else 'no_supported_units'
    if result.units:
        result.flags.append('identity_unresolved_within_cluster')
    return result
