import unittest

import numpy as np

from gensort.contracts import Block, Clock
from scripts.recurring import recurring


def split(*, local=0., remote=1., second_half=True, shuffled=False, masked=False, close=False):
    # Six contacts keep the reference median exactly zero on the two active sites.
    times = np.arange(48)*300 + 50
    if close:
        times[1] = times[0] + 200  # exactly 10 ms
    y = np.zeros((int(times[-1])+50, 6))
    valid = np.ones_like(y, bool)
    pulse = np.array([-.2, -.8, -1., -.8, -.2])
    for i, t in enumerate(times):
        minority = i % 4 == 0 and (second_half or i < 24)
        y[t-2:t+3, 0] = pulse * (local if minority else 1.)
        if minority:
            y[t-2:t+3, 3] = pulse * remote
    if masked:
        valid[times[4]+6, 2] = False  # last interpolation sample
    block = Block(Clock('s', 'adc', len(y), 0., 20000.), 0, tuple('abcdef'), ('a',)*3+('b',)*3,
                  y, valid, (1.,)*6, (0.,)*6)
    ids = list(range(len(times)))
    if shuffled:
        np.random.default_rng(42).shuffle(ids)
    return sorted(recurring(block, times, ids, {}))


class RecurringOwnership(unittest.TestCase):
    def test_silent_main_contact_and_permuted_rows(self):
        expected = list(range(0, 48, 4))
        self.assertEqual(split(), expected)
        self.assertEqual(split(shuffled=True), expected)

    def test_protect_real_local_spikes_even_when_attenuated(self):
        self.assertEqual(split(local=.2, remote=1.), [])
        self.assertEqual(split(local=.2, remote=0.), [])
        self.assertEqual(split(second_half=False), [])

    def test_exclude_close_and_invalid_support_before_learning(self):
        self.assertEqual(split(masked=True, close=True, shuffled=True), list(range(8, 48, 4)))
