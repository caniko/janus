"""Transfer a frozen discovery bank to an independent, complete voltage block."""
import numpy as np
from scipy.signal import correlate, find_peaks

from ..contracts import Event
from ..objective import HISTORY


def integer_kernel(unit, coefficients):
    """Cubic B-spline at integer offsets, with zero-extended knots."""
    pad = np.pad(coefficients,((2,2),(0,0)))
    return (pad[:-2]+4*pad[1:-1]+pad[2:])*(unit.baseline_amplitude_uv/6)


def projection(y, kernel, backend):
    """Zero-padded, centered odd-grid correlation; never silently change devices."""
    if backend == 'reference':
        return sum(correlate(a,b,mode='same',method='direct') for a,b in zip(y.T,kernel.T))
    if backend not in ('cpu','cuda'):
        raise ValueError('unknown projection backend')
    import torch
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('strict deterministic algorithms required; select reference for CPU fallback')
    if backend == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; select reference for CPU fallback')
    signal = torch.as_tensor(y.T,device=backend,dtype=torch.float64)
    weights = torch.as_tensor(kernel.T,device=backend,dtype=torch.float64)
    return torch.nn.functional.conv1d(signal[None],weights[None],padding=len(kernel)//2)[0,0].cpu().numpy()


def _innovations(y, block, noise):
    if noise is None:
        return y
    import torch
    op = noise.condition(block.valid)
    white = next(op.whiten(torch.from_numpy(y))).numpy()
    # Preserve acquisition indices. Excluded prefix cannot enter a retained peak.
    return np.pad(white,((HISTORY,0),(0,0)))


def matched_seeds(block, units, coefficients, *, min_snr=7., backend='reference', noise=None,
                  calibration=None):
    """Project on the integer grid. Freeze center and score MAD on calibration if supplied."""
    proposals = _score_proposals(block,units,coefficients,min_snr,backend,noise,calibration)
    return _select_seeds(block,proposals)


def _broad_match(block, center, t, wave):
    """Reject common-mode matches without the learned differential footprint."""
    # Use the central lobes; the flanks may include an adjacent spike.
    mid = len(wave)//2
    h = min(mid, max(1, round(.00033*block.clock.rate_hz)))
    wave = wave[mid-h:mid+h+1]
    voltage = block.raw[t-h:t+h+1]*block.gain_uv + block.offset_uv - center

    def explains(x, template, fraction):
        # Fraction of squared voltage explained by a positive scaled template.
        dot = np.sum(x*template)
        return dot > 0 and dot*dot >= fraction*np.sum(x*x)*np.sum(template*template)

    return (explains(voltage, wave, .5)
            and explains(voltage-np.median(voltage, axis=1, keepdims=True),
                         wave-np.median(wave, axis=1, keepdims=True), 1/3))


def _score_proposals(block, units, coefficients, min_snr, backend, noise, calibration):
    if (block.operator_id != 'measured_uv' or not block.valid.all() or block.clock.rate_hz is None
            or not np.isfinite(min_snr) or min_snr<=0):
        raise ValueError('regular complete measured block and positive threshold required')
    if calibration is not None and (calibration.operator_id!=block.operator_id
            or calibration.channel_ids!=block.channel_ids or calibration.group_ids!=block.group_ids
            or calibration.clock.rate_hz!=block.clock.rate_hz or not calibration.valid.all()):
        raise ValueError('incompatible calibration block')
    train = block if calibration is None else calibration
    reference = train.voltage()
    center = np.median(reference,axis=0)
    reference -= center
    reference = _innovations(reference,train,noise)
    if train is block:
        y = reference
    else:
        voltage = block.voltage()
        voltage -= center
        y = _innovations(voltage,block,noise)
    proposals = []
    for unit,c in zip(units,coefficients,strict=True):
        if (unit.support_channel_ids != block.channel_ids or c.shape[1]!=len(block.channel_ids)
                or c.shape!=coefficients[0].shape or len(c)%2!=1 or not np.isfinite(c).all()):
            raise ValueError('project bank onto measured contacts and a common odd grid first')
        kernel = integer_kernel(unit,c)
        broad = kernel[1:-1] if unit.template_version == 'broad-support-1' else None
        margin = len(kernel)//2+2+HISTORY
        if noise is not None:
            import torch
            # Include the complete AR tail and balance the grid on the left.
            raw = np.pad(kernel,((HISTORY,HISTORY),(0,0)))
            op = noise.condition(np.ones(raw.shape,bool))
            white = next(op.whiten(torch.from_numpy(raw))).numpy()
            kernel = np.pad(white,((HISTORY,0),(0,0)))
        norm = np.linalg.norm(kernel)
        if norm==0:
            continue
        kernel /= norm
        scores = projection(y,kernel,backend)
        background = scores if train is block else projection(reference,kernel,backend)
        sigma = np.median(abs(background-np.median(background)))/.67448975
        peaks,_ = find_peaks(scores,height=max(.25*norm,min_snr*sigma),distance=3)
        for t in peaks:
            if margin<=t<len(y)-margin:
                if broad is not None and not _broad_match(block, center, t, broad):
                    continue
                proposals.append((scores[t],int(t),unit,kernel,float(min(scores[t]/norm,4.))))
    return proposals


def _select_seeds(block, proposals):
    accepted = []
    # Compare atoms on the voltage clock, not their local template grids:
    # opposite trigger lobes can yield different origins for the same pulse.
    by_time = {}
    def competing(t,kernel):
        size = len(kernel)
        for u in range(t-size+1,t+size):
            for other in by_time.get(u,()):
                i,j = max(u-t,0),max(t-u,0)
                if np.sum(kernel[i:size-j]*other[j:size-i])>.8:
                    return True
        return False
    for row in sorted(proposals,key=lambda p:(-p[0],p[1],p[2].key)):
        if not competing(row[1],row[3]):
            by_time.setdefault(row[1],[]).append(row[3])
            accepted.append(row)
    events = []
    for _,t,u,_,amp in sorted(accepted,key=lambda p:(p[1],p[2].key)):
        i = block.start+t
        events.append(Event(event_id=f'{block.clock.segment_id}:{i}:{len(events)}',unit_id=u.unit_id,
                            template_version=u.template_version,segment_id=block.clock.segment_id,
                            clock_id=block.clock.clock_id,sample_index=i,fractional_offset=0.,
                            time_seconds=block.clock.seconds(i),amplitude_rel=amp,status='provisional'))
    return events
