import unittest

import numpy as np

from scripts.follower_landmark import _mark, _measure, _ordering, _permutations


class FollowerLandmark(unittest.TestCase):
    def test_earliest_tied_crest_and_first_fractional_return(self):
        y = np.zeros(28)
        y[8:14] = [8., 7., 3., 8., 6., 0.]
        self.assertEqual(_mark(y, 11), (8, 9.75))
        y[11] = 10.
        self.assertEqual(_mark(y, 11), (11, 12+1/6))
        y[12:18] = 6.
        self.assertEqual(_mark(y, 11), (11, None))
        y[17] = 5.
        self.assertEqual(_mark(y, 11), (11, 17.))

    def test_opposite_half_only_and_no_interpolation_across_boundary(self):
        start = 173
        x = np.ones((10000, 5))
        leaders = np.arange(600, 5000, 600)
        x[leaders, 2] = -30.
        x[6000:6003, 2] = [-10., -7., -3.]
        train = start+np.column_stack((leaders, leaders+50)).ravel()
        original = start+np.array([770.25, 5001.25, 6000.25])
        marks = _measure(x, start, train, original)
        self.assertEqual(marks['links'], [[[0, 1]], [[14, 15]], []])
        self.assertEqual(marks['supported'], [False, False, True])
        self.assertEqual(marks['half_height'][:2], original[:2].tolist())
        self.assertTrue(start+6001 < marks['half_height'][2] < start+6002)
        x[5200:5800, 0] = 200.
        self.assertEqual(_measure(x, start, train, original)['folds'][1], marks['folds'][1])
        self.assertEqual(_measure(x, start, train[2:], original)['half_height'], original.tolist())

    def test_order_counts_bursts_not_calls_and_excludes_ambiguous_links(self):
        a, b = [0, 1], [2, 3]
        links = [[a], [a], [a], [a, b], [b], [b], [b], []]
        hit = np.array([False, False, True, False, True, False, True, False])
        self.assertEqual(_ordering(links, hit, ~hit, np.ones(len(hit), bool)),
                         dict(doublets=2, outside_first=1, outside_last=0, interleaved=1))

    def test_permutation_preserves_each_half_and_does_not_move_unsupported_calls(self):
        original = np.arange(5.)*100
        trials = _permutations(original, original+[1, 2, 0, -4, -5],
                               np.array([False, False, False, True, True]),
                               np.array([True, True, False, True, True]))
        delta = trials-original
        self.assertTrue(np.all(np.sort(delta[:, :2], axis=1) == [1, 2]))
        self.assertTrue(np.all(delta[:, 2] == 0))
        self.assertTrue(np.all(np.sort(delta[:, 3:], axis=1) == [-5, -4]))
        self.assertTrue(np.any(delta[:, 0] == 2))
