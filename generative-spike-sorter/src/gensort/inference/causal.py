"""Experimental 20 kHz proposal stream. No offline revisions or final assignments."""
import numpy as np

from ..contracts import Event
from .transfer import integer_kernel


class CausalFilter:
    """One fixed unit per disjoint, zero-baseline channel group and segment.

    Push 1..32 acquired frames. Center t consumes t-12 through t+12;
    packet delivery may add up to 31 frames. No extrapolation at either end.
    Rejected packets are not consumed; skipping their indices resets history.
    """
    def __init__(self,clock,unit,coefficients,*,projected_sd_uv):
        c = np.asarray(coefficients,dtype=np.float64)
        n = len(unit.support_channel_ids)
        if (clock.rate_hz!=20000 or c.shape!=(21,n) or not np.isfinite(c).all()
                or not np.isfinite(projected_sd_uv) or projected_sd_uv<=0):
            raise ValueError('unsupported clock, template or projected noise scale')
        kernel = integer_kernel(unit,c)
        norm = np.linalg.norm(kernel)
        if not np.isfinite(norm) or norm<=0:
            raise ValueError('degenerate filter')
        self._clock = clock
        self._unit = unit
        self._kernel = kernel/norm
        self._norm = norm
        self._threshold = max(.25*norm,7*projected_sd_uv)
        self._buffer = np.empty((24+32,n),dtype=np.float64)
        self._count = 0
        self._next = 0
        self._last = -3
        self.dropped_frames = 0

    @property
    def state_bytes(self):
        return self._kernel.nbytes+self._buffer.nbytes

    def push(self,packet):
        if (packet.clock.rate_hz is None or packet.clock!=self._clock or packet.start<self._next
                or packet.channel_ids!=self._unit.support_channel_ids
                or tuple(dict.fromkeys(packet.group_ids))!=self._unit.group_ids
                or packet.operator_id!='measured_uv' or len(packet.raw)>32 or not packet.valid.all()):
            raise ValueError('need ordered complete packets on the declared channel group and clock')
        y = packet.voltage()
        if packet.start>self._next:
            self.dropped_frames += packet.start-self._next
            self._count = 0
            self._last = -3
        size = self._count+len(y)
        self._buffer[self._count:size] = y
        events = []
        if size>=25:
            scores = sum(np.correlate(a,k,'valid') for a,k in zip(self._buffer[:size].T,self._kernel.T))
            mid = scores[1:-1]
            for i in np.flatnonzero((mid>=self._threshold)&(mid>scores[:-2])&(mid>=scores[2:])):
                t = packet.start-self._count+12+int(i)
                if t-self._last<3:
                    continue
                self._last = t
                u = self._unit
                events.append(Event(event_id=f'{self._clock.segment_id}:{t}:{u.unit_id}:{u.template_version}',
                                    segment_id=self._clock.segment_id,clock_id=self._clock.clock_id,
                                    unit_id=u.unit_id,template_version=u.template_version,sample_index=t,
                                    fractional_offset=0.,time_seconds=self._clock.seconds(t),
                                    amplitude_rel=float(min(mid[i]/self._norm,4.)),status='provisional'))
        if size>24:
            self._buffer[:24] = self._buffer[size-24:size]
        self._count = min(24,size)
        self._next = packet.stop
        return events
