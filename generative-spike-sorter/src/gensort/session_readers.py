"""Local session readers. Preserve hardware counters separately from mapped seconds."""
from contextlib import ExitStack
import json
from pathlib import Path
import re
import numpy as np

from .contracts import Block,Clock,finite,identifiers,unique_ids
from .readers import NCS,NWB,_columns


def _limit(start,stop,n):
    if stop-start>n:
        raise ValueError('window exceeds reader budget')


def _intervals(length,rate,counters,times):
    if not length:
        raise ValueError('empty recording')
    reasons = {0:'start'}
    for i in range(0,length,8192):
        rows = slice(max(i-1,0),min(i+8192,length))
        if times is not None:
            part = times[rows]
            if not np.isfinite(part).all():
                raise ValueError('nonfinite clock')
            dt = np.diff(part)
            for k in np.flatnonzero((dt<=0)|(dt>1.5/rate)):
                reasons[int(rows.start+k+1)] = 'time reset' if dt[k]<=0 else 'time gap'
        if counters is not None:
            diff = np.diff(counters[rows])
            for k in np.flatnonzero(diff!=1):
                reasons[int(rows.start+k+1)] = 'counter reset' if diff[k]<=0 else 'counter gap'
    edges = sorted(reasons)+[length]
    return [(a,b,reasons[a]) for a,b in zip(edges,edges[1:])]


def _clock(sid,cid,a,b,start,stop,rate,origin,times):
    if times is None:
        return Clock(sid,cid,b-a,origin,rate)
    lo = max(0,start-1)
    return Clock(sid,cid,b-a,float(times[a]),None,np.array(times[a+lo:min(b,a+stop+1)],dtype=np.float64),lo)


class OpenEphys:
    """One exact local binary stream. GUI 0.5 or 0.6+ clock conventions."""
    def __init__(self,root,*,node,experiment,recording,stream,group_id,max_frames=65536):
        identifiers(node,experiment,recording,stream,group_id)
        if (not re.fullmatch(r'Record Node [0-9]+',node) or not re.fullmatch(r'experiment[0-9]+',experiment)
                or not re.fullmatch(r'recording[0-9]+',recording) or Path(stream).name!=stream or stream=='..'):
            raise ValueError('select exact node, experiment, recording and stream')
        base = Path(root)/node/experiment/recording
        meta = json.loads((base/'structure.oebin').read_text())
        self.version = meta['GUI version']
        if not re.fullmatch(r'0\.[5-9][0-9]*\.[0-9]+',self.version):
            raise ValueError('unsupported GUI version')
        current = int(self.version.split('.')[1])>=6
        self.info, = [v for v in meta['continuous'] if v['folder_name'].rstrip('/')==stream]
        folder = base/'continuous'/stream
        self.rate = float(self.info['sample_rate'])
        finite(self.rate,positive=True)
        channels = self.info['channels']
        self.channel_ids = unique_ids([v['channel_name'] for v in channels])
        self.roles = tuple('adc' if 'ADC' in name.upper() else 'headstage' for name in self.channel_ids)
        self.gains = tuple(float(v['bit_volts'])*{'uV':1.,'µV':1.,'V':1e6}[v['units']] for v in channels)
        for gain in self.gains:
            finite(gain,positive=True)
        self.group,self.max_frames = group_id,max_frames
        self.clock_id = '/'.join((node,experiment,recording,stream))
        self.counters = np.load(folder/('sample_numbers.npy' if current else 'timestamps.npy'),mmap_mode='r')
        sync = folder/('timestamps.npy' if current else 'synchronized_timestamps.npy')
        self.times = np.load(sync,mmap_mode='r') if current or sync.exists() else None
        self.data = np.memmap(folder/'continuous.dat',dtype='<i2',mode='r')
        n = len(self.counters)
        if (self.counters.shape!=(n,) or self.counters.dtype!='<i8' or self.info['num_channels']!=len(channels)
                or self.data.size!=n*len(channels) or (not current and (folder/'sample_numbers.npy').exists())
                or (self.times is not None and (self.times.shape!=(n,) or self.times.dtype!='<f8'))):
            raise ValueError('inconsistent version, length or clock type')
        self.data = self.data.reshape(n,-1)
        self.intervals = {str(i):row for i,row in enumerate(_intervals(n,self.rate,self.counters,self.times))}

    def read(self,segment_id,start,stop,channel_ids):
        _limit(start,stop,self.max_frames)
        a,b,_ = self.intervals[segment_id]
        cols = _columns(b-a,start,stop,self.channel_ids,channel_ids)
        raw = self.data[a+start:a+stop,cols].copy()
        clock = _clock(segment_id,self.clock_id,a,b,start,stop,self.rate,int(self.counters[a])/self.rate,self.times)
        return Block(clock,start,tuple(channel_ids),(self.group,)*len(cols),raw,(raw!=-32768)&(raw!=32767),
                     tuple(self.gains[i] for i in cols),(0.,)*len(cols))


class Interface:
    """Pinned calibrated trace adapter. Never call unbounded get_times()."""
    def __init__(self,recording,*,clock_id,groups,max_frames=65536):
        import spikeinterface as si
        if si.__version__!='0.106.0' or not recording.has_scaleable_traces():
            raise ValueError('requires calibrated SpikeInterface 0.106.0')
        self.version = si.__version__
        self.source,self.max_frames = recording,max_frames
        self.channel_ids = unique_ids(list(map(str,recording.channel_ids)))
        self.groups = tuple(groups[k] for k in self.channel_ids)
        self.rate = recording.get_sampling_frequency()
        self.intervals = {}
        self.clock_id = clock_id
        for i in range(recording.get_num_segments()):
            info = recording.get_time_info(i)
            n = recording.get_num_samples(i)
            times = info['time_vector']
            if times is not None and times.shape!=(n,):
                raise ValueError('time length mismatch')
            for a,b,reason in _intervals(n,self.rate,None,times):
                self.intervals[str(len(self.intervals))] = i,a,b,reason

    def read(self,segment_id,start,stop,channel_ids):
        _limit(start,stop,self.max_frames)
        i,a,b,_ = self.intervals[segment_id]
        cols = _columns(b-a,start,stop,self.channel_ids,channel_ids)
        info = self.source.get_time_info(i)
        clock = _clock(segment_id,self.clock_id,a,b,start,stop,self.rate,float(info['t_start'] or 0.),info['time_vector'])
        y = self.source.get_traces(segment_index=i,start_frame=a+start,end_frame=a+stop,
                                   channel_ids=self.source.channel_ids[cols],return_in_uV=True).astype(np.float64,copy=True)
        return Block(clock,start,tuple(channel_ids),tuple(self.groups[j] for j in cols),y,np.isfinite(y),(1.,)*len(cols),(0.,)*len(cols))


class SessionNWB(NWB):
    """Require explicit index budgets on file-like range sources."""
    def __init__(self,path,series_path,*,role,max_frames=65536,**options):
        if hasattr(path,'read') and not options.get('prefix_frames'):
            raise ValueError('explicit remote index budget required')
        self.max_frames = max_frames
        super().__init__(path,series_path,role=role,**options)

    def read(self,segment_id,start,stop,channel_ids):
        _limit(start,stop,self.max_frames)
        return super().read(segment_id,start,stop,channel_ids)


class SessionNCS(ExitStack):
    """Partition unequal coverage at every observed endpoint on a common sample grid."""
    def __init__(self,paths,*,clock_id,group_id,max_frames=65536):
        super().__init__()
        self.max_frames = max_frames
        with ExitStack() as stack:
            inputs = [stack.enter_context(NCS([p],clock_id=clock_id,group_id=group_id)) for p in paths]
            self.channel_ids = unique_ids([x.channel_ids[0] for x in inputs])
            self.channels = dict(zip(self.channel_ids,inputs))
            self.clocks,self.coverage = {},{}
            if all(x.records==inputs[0].records for x in inputs):
                for sid,clock in inputs[0].clocks.items():
                    self.clocks[sid] = clock
                    self.coverage[sid] = {k:(sid,0) for k in self.channels}
            else:
                rate = inputs[0].clocks['0'].rate_hz
                origin = min(x.clocks['0'].origin_s for x in inputs)
                changes = {}
                for k,source in self.channels.items():
                    last = 0
                    for sid,c in source.clocks.items():
                        t = (c.origin_s-origin)*rate
                        start = round(t)
                        if c.rate_hz!=rate or start<last or abs(t-start)>rate*1e-6+1e-7:
                            raise ValueError('ambiguous cross-channel epoch or sample grid')
                        last = start+c.length
                        changes.setdefault(start,[]).append((k,sid))
                        changes.setdefault(last,[]).append((k,None))
                edges = sorted(changes)
                active = {}
                for lo,hi in zip(edges,edges[1:]):
                    for k,s in changes[lo]:
                        if s is None:
                            del active[k]
                        else:
                            active[k] = (s,lo)
                    present = {k:(s,lo-a) for k,(s,a) in active.items()}
                    if present:
                        sid = str(len(self.clocks))
                        self.clocks[sid] = Clock(sid,clock_id,hi-lo,origin+lo/rate,rate)
                        self.coverage[sid] = present
            self.enter_context(stack.pop_all())

    def read(self,segment_id,start,stop,channel_ids):
        _limit(start,stop,self.max_frames)
        clock = self.clocks[segment_id]
        _columns(clock.length,start,stop,self.channel_ids,channel_ids)
        present = self.coverage[segment_id]
        raw = np.zeros((stop-start,len(channel_ids)),dtype='<i2')
        valid = np.zeros_like(raw,bool)
        for j,k in enumerate(channel_ids):
            if k in present:
                sid,offset = present[k]
                block = self.channels[k].read(sid,start+offset,stop+offset,(k,))
                raw[:,j],valid[:,j] = block.raw[:,0],block.valid[:,0]
        return Block(clock,start,tuple(channel_ids),tuple(self.channels[k].group for k in channel_ids),raw,valid,
                     tuple(self.channels[k].gains[0] for k in channel_ids),(0.,)*len(channel_ids))
