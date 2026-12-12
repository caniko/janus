"""Original synthetic counters and ramps only. No recording bytes or third-party assets."""
from datetime import datetime, timezone
import struct
import numpy as np


def ncs(path, channel, gain, timestamps=(1000000, 1003000, 1050000, 10)):
    header = f'######## Neuralynx Data File Header\r\n-ADBitVolts {gain}\r\n-ADChannel {channel}\r\n'
    with path.open('xb') as f:
        f.write(header.encode().ljust(16384, b'\0'))
        for i, t in enumerate(timestamps):
            f.write(struct.pack('<QIII', t, channel, 1000, 3))
            f.write(struct.pack('<512h', *range(3*i, 3*i+3), *([999]*509)))


def nwb(path):
    from pynwb import NWBFile, NWBHDF5IO, validate
    from pynwb.ecephys import ElectricalSeries
    f = NWBFile('synthetic', 'test', datetime(2026,1,1,tzinfo=timezone.utc),
                timestamps_reference_time=datetime(2025,12,31,tzinfo=timezone.utc))
    group = f.create_electrode_group('tet', 'example', 'synthetic', f.create_device('adc'))
    for i in [31, 5, 808]:
        f.add_electrode(id=i, location='synthetic', group=group)
    for name, timing in [('regular', dict(starting_time=2., rate=1000.)),
                         ('explicit', dict(timestamps=[1.,1.001,1.0021,2.,2.001,2.002]))]:
        region = f.create_electrode_table_region(region=[2,0], description='reversed subset')
        f.add_acquisition(ElectricalSeries(name=name, data=np.arange(12, dtype=np.int16).reshape(6,2),
                          electrodes=region, conversion=2e-6, channel_conversion=np.array([.5, 3.]),
                          offset=-1e-6, filtering='none', **timing))
    with NWBHDF5IO(str(path), 'w') as io:
        io.write(f)
    errors = validate(path=str(path))
    if errors:
        raise ValueError(errors)
