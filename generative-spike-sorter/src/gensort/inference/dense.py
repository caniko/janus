"""Sparse fixed-bank proposals. Only the proposal stage restricts spatial support."""
from dataclasses import dataclass,replace
import numpy as np
from scipy.signal import find_peaks

from .refine import _components,refine
from .transfer import integer_kernel,matched_seeds,projection
from ..contracts import Event
from ..objective import HISTORY


@dataclass(frozen=True)
class Atom:
    unit: object
    temporal: np.ndarray
    spatial: np.ndarray

    def coefficients(self):
        c = self.temporal @ self.spatial
        if (c.ndim!=2 or len(c)%2!=1 or len(c)<3 or not np.isfinite(c).all() or
                c.shape[1]!=len(self.unit.support_channel_ids) or not np.any(c)):
            raise ValueError('invalid local low-rank template')
        return c


def neighbors(positions,shanks,anchor,*,radius_um,max_contacts):
    """Fixed measured layout; never guess unknown contact geometry."""
    if (set(positions)!=set(shanks) or anchor not in positions or not np.isfinite(radius_um)
            or radius_um<=0 or max_contacts<1):
        raise ValueError('unsupported geometry')
    point = np.asarray(positions[anchor],dtype=float)
    if point.shape!=(3,):
        raise ValueError('expected XYZ in micrometers')
    distances = []
    for key,v in positions.items():
        if np.shape(v)!=(3,) or not np.isfinite(v).all():
            raise ValueError('unsupported coordinates')
        distance = np.linalg.norm(point-v)
        if shanks[key]==shanks[anchor] and distance<=radius_um:
            distances.append((distance,key))
    return tuple(k for _,k in sorted(distances)[:max_contacts])


def local_candidates(block,atom,*,backend='reference'):
    ids = atom.unit.support_channel_ids
    ix = [block.channel_ids.index(k) for k in ids]
    local = replace(block,channel_ids=ids,group_ids=tuple(block.group_ids[i] for i in ix),
                    raw=block.raw[:,ix],valid=block.valid[:,ix],gain_uv=tuple(block.gain_uv[i] for i in ix),
                    offset_uv=tuple(block.offset_uv[i] for i in ix))
    return matched_seeds(local,[atom.unit],[atom.coefficients()],backend=backend)


def marginal_proposals(block,noise,atoms):
    """Local Gaussian score for a direct, temporally white voltage model.

    Use the marginal covariance and the same centered, calibrated samples
    as refinement. Fitting a second baseline to each short tile biases
    near-threshold scores when a strong event occupies the same window.
    For other coordinate maps and temporal models keep the empirical route.
    """
    if noise.phi.shape[1] or not np.array_equal(noise.coordinates,np.eye(len(block.channel_ids))):
        return local_candidates
    filters = {}
    for atom in atoms:
        ix = [block.channel_ids.index(k) for k in atom.unit.support_channel_ids]
        wave = integer_kernel(atom.unit,atom.coefficients())
        weight = np.linalg.solve(noise.covariance[np.ix_(ix,ix)],wave.T).T
        norm = np.sqrt(np.sum(weight*wave))
        gain = np.asarray([block.gain_uv[i] for i in ix])
        offset = np.asarray([block.offset_uv[i] for i in ix])
        filters[atom.unit.key] = ix,weight/norm,norm,gain,offset

    def propose(window,atom):
        u = atom.unit
        ix,kernel,norm,gain,offset = filters[u.key]
        y = np.multiply(window.raw[:,ix],gain,dtype=np.float64)
        y += offset
        scores = projection(y,kernel,'reference')
        # A constrained optimum can sit on the lower amplitude bound
        # and still beat the null. Do not censor it before model selection.
        peaks,_ = find_peaks(scores,height=7.,distance=3)
        margin = len(kernel)//2+2+HISTORY
        events = []
        for peak in peaks:
            if not margin<=peak<len(y)-margin:
                continue
            amp = float(np.clip(scores[peak]/norm,.25,4.))
            if amp*norm*(scores[peak]-.5*amp*norm)<=12.:
                continue
            t = window.start+int(peak)
            events.append(Event(event_id=f'{window.clock.segment_id}:{t}:{u.unit_id}',unit_id=u.unit_id,
                                template_version=u.template_version,segment_id=window.clock.segment_id,
                                clock_id=window.clock.clock_id,sample_index=t,fractional_offset=0.,
                                time_seconds=window.clock.seconds(t),amplitude_rel=amp,status='provisional'))
        return events
    return propose


def dense_core(block,noise,atoms,start,stop,*,max_candidates=512,max_component=8,propose=None):
    """A centered measured core plus bounded context. Evaluate every move on full precision.

    Memory: O(C*window + C² + component*knots*C + sum of compact factors).
    No unit-by-time cache. Reject over-budget components, never split them.
    """
    if (block.operator_id!='measured_uv' or block.clock.rate_hz is None or not block.start<=start<stop<=block.stop
            or not block.valid.all() or not 1<=max_component<=16):
        raise ValueError('complete contiguous bounded core required')
    bank = {a.unit.key:a for a in atoms}
    if len(bank)!=len(atoms) or len({len(a.temporal) for a in atoms})!=1:
        raise ValueError('unique units on a common temporal grid required')
    radius = len(atoms[0].temporal)//2+3
    tile = 128
    pad = 2*(radius+HISTORY)
    guard = tile+pad
    if ((block.start and start-block.start<guard) or (block.stop<block.clock.length and block.stop-stop<guard)):
        raise ValueError('insufficient halo')
    if propose is None:
        propose = marginal_proposals(block,noise,atoms)
    candidates = []
    # Keep tile-local proposals (including the empirical fallback's noise
    # estimate) independent of the incidental duration of the I/O window.
    for t in range(block.start//tile*tile,block.stop,tile):
        a = max(0,t-pad)
        b = min(block.clock.length,t+tile+pad)
        if a<block.start or b>block.stop:
            continue
        sl = slice(a-block.start,b-block.start)
        window = replace(block,start=a,raw=block.raw[sl],valid=block.valid[sl])
        for key in sorted(bank):
            for e in propose(window,bank[key]):
                if t<=e.sample_index<t+tile:
                    eid = f'{e.segment_id}:{e.sample_index}:{e.unit_id}:{e.template_version}'
                    candidates.append(replace(e,event_id=eid))
                    if len(candidates)>max_candidates:
                        raise ValueError('candidate budget exceeded')
    accepted,trace = [],[]
    for group in _components(candidates,radius):
        lo,hi = group[0].sample_index,group[-1].sample_index
        if hi<start-1 or lo>=stop+1:
            continue
        first = ((block.start+pad+tile-1)//tile)*tile
        last = ((block.stop-pad)//tile)*tile
        if (len(group)>max_component or (block.start and lo-first<=pad)
                or (block.stop<block.clock.length and last-hi<=pad)):
            raise ValueError('increase halo or component budget')
        units,coeff = [],[]
        for key in sorted({e.key for e in group}):
            atom = bank[key]
            ix = [block.channel_ids.index(k) for k in atom.unit.support_channel_ids]
            c = np.zeros((len(atom.temporal),len(block.channel_ids)))
            c[:,ix] = atom.coefficients()
            units.append(replace(atom.unit,support_channel_ids=block.channel_ids,group_ids=tuple(dict.fromkeys(block.group_ids))))
            coeff.append(c)
        result = refine(block,noise,units,coeff,group)
        accepted.extend(e for e in result.events if start<=e.sample_index+e.fractional_offset<stop)
        if start<=lo<stop:
            trace.extend(result.trace)
    return accepted,trace
