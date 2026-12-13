from hashlib import sha256
from importlib.util import find_spec
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from fixtures.lab import ncs,nwb
from fixtures.open_ephys import binary
from gensort.session_readers import Interface,OpenEphys,SessionNCS,SessionNWB


def inspect_stream(root,modern):
    import spikeinterface.extractors as se
    spec = binary(root,modern)
    r = OpenEphys(root,**spec,group_id='headstage',max_frames=4)
    rec = se.read_openephys(root,load_sync_timestamps=True,stream_id='0')
    assert isinstance(rec.get_time_info(0)['time_vector'],np.memmap)
    bridge = Interface(rec,clock_id=r.clock_id,groups=dict.fromkeys(r.channel_ids,'headstage'),max_frames=4)
    assert len(bridge.intervals)==len(r.intervals)==3
    assert isinstance(r.times,np.memmap) and isinstance(r.counters,np.memmap)
    digest = sha256()
    for sid,(a,b,_) in r.intervals.items():
        x,y = [source.read(sid,1,4,('CH1','CH0')) for source in (r,bridge)]
        np.testing.assert_array_equal(x.voltage(),y.voltage())
        np.testing.assert_array_equal(x.clock.timestamps,y.clock.timestamps)
        assert x.clock.length==b-a and len(x.clock.timestamps)<=5
        digest.update(x.voltage().tobytes())
        digest.update(x.clock.timestamps.tobytes())
    return dict(gui=r.version,spikeinterface=bridge.version,intervals=r.intervals,sha256=digest.hexdigest())


class Sessions(unittest.TestCase):
    @unittest.skipUnless(find_spec('spikeinterface'),'requires SpikeInterface')
    def test_pinned_memmap(self):
        for modern in (True,False):
            with tempfile.TemporaryDirectory() as root:
                self.assertEqual(inspect_stream(root,modern)['intervals']['2'][2],'counter reset')

    def test_selection_and_bounds(self):
        with tempfile.TemporaryDirectory() as root:
            spec = binary(root)
            r = OpenEphys(root,**spec,group_id='g',max_frames=5)
            with self.assertRaises(ValueError):
                r.read('0',0,6,r.channel_ids)
            with self.assertRaises(ValueError):
                r.read('0',8190,8193,r.channel_ids)
            with self.assertRaises(ValueError):
                OpenEphys(root,**(spec|dict(stream='other')),group_id='g')
            p = next(Path(root).rglob('sample_numbers.npy'))
            np.save(p,np.arange(7))
            with self.assertRaises(ValueError):
                OpenEphys(root,**spec,group_id='g')

    def test_unequal_ncs(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root)/f'{k}.ncs' for k in range(2)]
            ncs(paths[0],0,1e-6,[1000000,1003000])
            ncs(paths[1],1,2e-6,[1003000,1006000])
            with SessionNCS(paths,clock_id='a',group_id='g') as r:
                self.assertEqual([x.length for x in r.clocks.values()],[3,3,3])
                self.assertTrue(np.isnan(r.read('0',0,3,r.channel_ids).voltage()[:,1]).all())
                both = r.read('1',0,3,r.channel_ids)
                self.assertEqual(both.clock.seconds(0),1.003)
            np.testing.assert_array_equal(both.voltage(),[[3,0],[4,2],[5,4]])

    @unittest.skipUnless(find_spec('pynwb'),'requires PyNWB')
    def test_explicit_bounds(self):
        with self.assertRaises(ValueError):
            SessionNWB(io.BytesIO(),'/acquisition/regular',role='raw')
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/'tiny.nwb'
            nwb(p)
            with SessionNWB(p,'/acquisition/explicit',role='raw',max_step_s=.002,max_frames=2) as r:
                with self.assertRaises(ValueError):
                    r.read('0',0,3,r.channel_ids)
                self.assertEqual(r.read('1',0,2,r.channel_ids).clock.seconds(1),2.001)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps([inspect_stream(Path(root)/str(m),m) for m in (False,True)],allow_nan=False))
