from dataclasses import asdict
from datetime import datetime,timezone
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from gensort.contracts import Block,Clock,Unit,Event
from gensort.nwb_export import export_nwb,native_tables
from gensort.readers import NWB


def example(path):
    from pynwb import NWBHDF5IO,validate
    blocks = []
    events = []
    unit = Unit(unit_id='cell A',template_version='v2',baseline_amplitude_uv=45.,reference_grid_id='physical',
                baseline_status='declared_reference',calibration_record_id='cal',support_channel_ids=('a','b'),group_ids=('g',))
    for i,c in enumerate((Clock('pre','adc',8,1.,1000.),Clock('post','adc',8,3.,None,3.+np.arange(8)*.00101))):
        valid = np.ones((8,2),bool)
        valid[6,1] = False
        x = np.arange(16,dtype=np.int16).reshape(8,2)+i
        blocks.append(Block(c,0,('a','b'),('g','g'),x,valid,(.25,2.),(-1.,3.)))
        events.append(Event(event_id=f'e{i}',unit_id='cell A',template_version='v2',segment_id=c.segment_id,clock_id='adc',
                            sample_index=3,fractional_offset=-.25,time_seconds=c.seconds(3,-.25),amplitude_rel=.78,status='assigned'))
    sources = [dict(locator='synthetic-ramp',sha256=sha256(b''.join(b.raw.tobytes() for b in blocks)).hexdigest())]
    alternatives = [dict(event_id='e0',kind='no_event',delta_nll_penalized=4.5)]
    unresolved = [dict(event_id='miss',kind='unassigned_unit',amplitude_rel=None)]
    export_nwb(path,identifier='synthetic',reference=datetime(2026,1,1,tzinfo=timezone.utc),blocks=blocks,
               units=[unit],events=events,sources=sources,alternatives=alternatives,unresolved=unresolved)
    assert not validate(path=str(path))
    with NWBHDF5IO(str(path),'r') as stream:
        f = stream.read()
        rows = native_tables(f)
        assert rows['sources']==sources and rows['alternatives']==alternatives and rows['unresolved']==unresolved
        assert rows['events']==[asdict(e) for e in events]
        assert rows['native_units']==json.loads(json.dumps([asdict(unit)]))
        assert len(rows['exclusions'])==2 and f.units['source_unit_id'][0]=='cell A'
        np.testing.assert_array_equal(f.units['spike_times'][0],[e.time_seconds for e in events])
        assert len(f.units['obs_intervals'][0])==4
    for row,b in zip(rows['segments'],blocks,strict=True):
        with NWB(path,'/acquisition/'+row['series'],role='raw',max_step_s=.002) as r:
            y = r.read('0',0,8,r.channel_ids)
            np.testing.assert_allclose(y.voltage(),b.voltage(),equal_nan=True)
            assert y.clock.seconds(3,-.25)==b.clock.seconds(3,-.25)
    return rows


@unittest.skipUnless(find_spec('pynwb'),'requires PyNWB')
class Export(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/'test.nwb'
            self.assertEqual(example(p)['events'][1]['segment_id'],'post')
            with self.assertRaises(FileExistsError):
                example(p)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(example(Path(root)/'test.nwb'),sort_keys=True,allow_nan=False))
