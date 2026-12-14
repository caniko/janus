from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class PairedTiming(unittest.TestCase):
    def test_half_frames_and_common_support_in_both_windows(self):
        from scripts.paired_rejection import _windows

        # ADC tick 947285 rounds down if 30 s is subtracted before scaling.
        offsets = np.array([0, 11999, 12000, 47284, 47285, 47286, 887999, 888000])
        times = np.concatenate([offsets + 900000, offsets + 1800000]) / 30000
        first, second = _windows(times)
        for centers, total in (first, second):
            self.assertEqual(total, 8)
            self.assertEqual(centers.tolist(), [6000, 23642, 23643, 23643, 444000])

    def test_subtick_reference_is_not_silently_quantized(self):
        from scripts.paired_rejection import _windows

        with self.assertRaisesRegex(ValueError, 'acquisition grid'):
            list(_windows(np.array([947285.25 / 30000])))

    def test_one_window_cannot_establish_signal_removal(self):
        from scripts.paired_rejection import compare

        pulse = np.zeros((2, 31, 1))
        pulse[0, 15, 0] = -1.
        absent = np.zeros_like(pulse)
        waves = dict(raw=[pulse, pulse], fit=[pulse, absent], delayed=[absent, absent])
        result = compare(waves, dict(raw=[[1.], [1.]], fit=[[1.], [0.]], delayed=[[0.], [0.]]))
        self.assertEqual(result['supported'], [0])
        self.assertEqual(result['fit']['removed'], [])
        self.assertEqual(result['delayed']['removed'], [0])
        self.assertEqual(result['delayed']['normalized'], [None])
