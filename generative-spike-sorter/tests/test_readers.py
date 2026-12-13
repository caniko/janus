from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec
import numpy as np

from fixtures.lab import ncs, nwb
from gensort.readers import NCS, NWB


class Lab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_prefix_order_and_clocks(self):
        paths = [self.root / f'{i}.ncs' for i in range(4)]
        for i, p in enumerate(paths):
            ncs(p, i, (i+1)*1e-6)
        with NCS(paths, group_id='t', clock_id='lab') as f:
            self.assertEqual([x.length for x in f.clocks.values()], [6,3,3])
            b = f.read('0', 2, 5, ('3','0'))
            self.assertEqual(f.clocks['1'].seconds(0), 1.05)
            self.assertEqual(f.reasons['2'], 'reset')
            with self.assertRaises(ValueError):
                f.read('0', 4, 7, ('0',))
        np.testing.assert_equal(b.raw, [[2,2],[3,3],[4,4]])
        np.testing.assert_allclose(b.voltage(), [[8,2],[12,3],[16,4]])
        self.assertTrue(all(h.closed for h in f.files))
        other = self.root/'bad.ncs'
        ncs(other, 8, 1.e-6, [1])
        with self.assertRaises(ValueError):
            NCS(paths+[other], group_id='t', clock_id='lab')
        with other.open('ab') as stream:
            stream.write(b'x')
        with self.assertRaises(ValueError):
            NCS([other], group_id='t', clock_id='lab')

    def test_partial_bytes(self):
        stored = Path(__file__).parent / 'fixtures' / 'partial.ncs'
        generated = self.root / 'comparison.ncs'
        ncs(generated, 7, 2.e-6, [1000000])
        self.assertEqual(stored.read_bytes(), generated.read_bytes())
        with NCS([stored], group_id='synthetic', clock_id='test') as f:
            self.assertEqual(f.clocks['0'].length, 3)
            np.testing.assert_equal(f.read('0', 0, 3, ('7',)).voltage(), [[0.], [2.], [4.]])

    @unittest.skipUnless(find_spec('pynwb'), 'io extra required')
    def test_series(self):
        path = self.root/'ramps.nwb'
        nwb(path)
        with NWB(path, '/acquisition/regular', role='raw') as f:
            self.assertEqual(f.channel_ids, ('808','31'))
            self.assertEqual(f.filtering, 'none')
            self.assertIn('2025-12-31', f.reference)
            b = f.read('0', 1, 3, ('31','808'))
            self.assertEqual(b.clock.seconds(1), 2.001)
        self.assertFalse(f.data.id.valid)
        np.testing.assert_array_equal(b.raw, [[3,2],[5,4]])
        np.testing.assert_allclose(b.voltage(), [[17,1],[29,3]])
        with NWB(path, '/acquisition/explicit', role='raw', max_step_s=.002) as f:
            self.assertEqual(f.intervals, {'0':(0,3),'1':(3,6)})
            first = f.read('0', 2, 3, ('31',))
            self.assertAlmostEqual(first.clock.seconds(2, -.5), 1.00155)
            np.testing.assert_allclose(f.read('1', 0, 1, ('808',)).voltage(), [[5]])
            with self.assertRaises(ValueError):
                f.read('0', 2, 4, ('808',))
        with NWB(path, '/acquisition/explicit', role='raw', max_step_s=.002, prefix_frames=3) as f:
            self.assertEqual(f.intervals, {'0': (0, 3)})
            b = f.read('0', 0, 2, ('808',))
            with self.assertRaises(ValueError):
                f.read('0', 0, 4, ('808',))
        np.testing.assert_array_equal(b.clock.timestamps, [1., 1.001, 1.0021])
        with NWB(path, '/acquisition/regular', role='raw', prefix_frames=2) as f:
            self.assertEqual(f.read('0', 1, 2, ('31',)).clock.length, 2)
        with self.assertRaises(ValueError):
            NWB(path, '/acquisition/regular', role='raw', prefix_frames=7)
        with self.assertRaises(ValueError):
            NWB(path, '/acquisition/explicit', role='raw')
        import h5py
        with h5py.File(path, 'r+') as f:
            f['acquisition/regular/data'].attrs['conversion'] = 0.
        with self.assertRaises(ValueError):
            NWB(path, '/acquisition/regular', role='raw')

    @unittest.skipUnless(find_spec('spikeinterface'), 'io extra required')
    def test_si_calibration(self):
        from spikeinterface.core import NumpyRecording
        r = NumpyRecording([np.arange(12, dtype='int16').reshape(6,2)], 1000., channel_ids=[808,31])
        r.set_channel_gains([1.,6.])
        r.set_channel_offsets([-1.,-1.])
        np.testing.assert_equal(r.get_traces(start_frame=1, end_frame=3, channel_ids=[31,808],
                                             return_in_uV=True), [[17,1],[29,3]])
