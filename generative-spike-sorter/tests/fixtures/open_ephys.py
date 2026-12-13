"""Original synthetic counter ramps; generated in temporary storage, no lab bytes."""
import json
from pathlib import Path
import numpy as np


def binary(root,modern=True,*,n=16390,discontinuous=True):
    spec = dict(node='Record Node 101',experiment='experiment1',recording='recording1',stream='source-101')
    p = Path(root)/spec['node']/spec['experiment']/spec['recording']
    stream = p/'continuous'/spec['stream']
    stream.mkdir(parents=True)
    channels = [dict(channel_name=f'CH{i}',units='uV',bit_volts=.25*(i+1),description='synthetic') for i in range(2)]
    s = dict(folder_name='source-101/',stream_name='source',sample_rate=20000.,num_channels=2,channels=channels,
             source_processor_name='source',source_processor_id=101,recorded_processor_id=101)
    meta = {'GUI version':'0.6.7' if modern else '0.5.4','continuous':[s],'events':[],'spikes':[]}
    (p/'structure.oebin').write_text(json.dumps(meta))
    np.arange(2*n,dtype='<i2').tofile(stream/'continuous.dat')
    samples = np.arange(n,dtype='<i8')+700
    if discontinuous:
        samples[8192:] += 20
        samples[16384:] -= samples[16384]
    np.save(stream/('sample_numbers.npy' if modern else 'timestamps.npy'),samples)
    np.save(stream/('timestamps.npy' if modern else 'synchronized_timestamps.npy'),samples/20000.0001+2.)
    return spec
