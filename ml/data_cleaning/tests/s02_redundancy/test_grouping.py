"""Domain tests: near-duplicate grouping per video, representative choice, event windows."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s02_redundancy.domain.grouping import group_frames, in_windows

from .helpers import features

FOUR_BITS = 0b1111
FIVE_BITS = 0b11111
EIGHT_BITS = 0b11111111


def run(frames, max_hamming=4, max_mse=25.0):
    return group_frames(frames, max_hamming, max_mse)


class GroupingThresholdTest(unittest.TestCase):
    def test_frame_at_both_limits_joins_the_group(self):
        # Hamming 4 <= 4 and MSE (105 - 100)^2 = 25 <= 25.
        decisions = run([features("a"), features("b", phash=FOUR_BITS, thumb_value=105.0)])
        self.assertEqual([d.group for d in decisions], [0, 0])
        self.assertEqual(decisions[1].hamming_to_rep, 4)
        self.assertAlmostEqual(decisions[1].mse_to_rep, 25.0)
        self.assertTrue(decisions[1].redundant)

    def test_hamming_over_the_limit_starts_a_new_group(self):
        decisions = run([features("a"), features("b", phash=FIVE_BITS)])
        self.assertEqual([d.group for d in decisions], [0, 1])
        self.assertEqual([d.redundant for d in decisions], [False, False])

    def test_mse_over_the_limit_starts_a_new_group(self):
        # Same hash, but the pixels differ: (105.1 - 100)^2 = 26.01 > 25.
        decisions = run([features("a"), features("b", thumb_value=105.1)])
        self.assertEqual([d.group for d in decisions], [0, 1])

    def test_only_the_current_group_is_compared(self):
        # a, a different frame, then a copy of a: frame order breaks the run.
        decisions = run([features("a"), features("x", phash=2 ** 64 - 1, thumb_value=0.0),
                         features("a2")])
        self.assertEqual([d.group for d in decisions], [0, 1, 2])

    def test_empty_input(self):
        self.assertEqual(run([]), [])


class RepresentativeTest(unittest.TestCase):
    def test_sharpest_frame_is_the_representative(self):
        decisions = run([features("a", sharpness=5.0), features("b", sharpness=50.0),
                         features("c", sharpness=20.0)])
        self.assertEqual({d.representative_frame_id for d in decisions}, {"b"})
        self.assertEqual([d.is_representative for d in decisions], [False, True, False])
        self.assertEqual([d.redundant for d in decisions], [True, False, True])

    def test_tie_goes_to_the_earliest_frame(self):
        decisions = run([features("a", sharpness=7.0), features("b", sharpness=7.0)])
        self.assertEqual([d.representative_frame_id for d in decisions], ["a", "a"])
        self.assertTrue(decisions[0].is_representative)

    def test_join_is_tested_against_the_current_representative(self):
        # b becomes the representative (sharper); c is 4 bits from b but 8 from a.
        decisions = run([features("a", sharpness=10.0),
                         features("b", phash=FOUR_BITS, sharpness=20.0),
                         features("c", phash=EIGHT_BITS, sharpness=1.0)])
        self.assertEqual([d.group for d in decisions], [0, 0, 0])
        self.assertEqual(decisions[0].representative_frame_id, "b")
        # Distances are reported against the final representative.
        self.assertEqual([d.hamming_to_rep for d in decisions], [4, 0, 4])
        self.assertEqual(decisions[1].mse_to_rep, 0.0)


class EventWindowTest(unittest.TestCase):
    def test_frames_inside_event_windows_are_never_redundant(self):
        decisions = run([features("a", sharpness=50.0), features("b", in_event_window=True),
                         features("c")])
        self.assertEqual([d.group for d in decisions], [0, 0, 0])
        self.assertEqual([d.in_event_window for d in decisions], [False, True, False])
        self.assertEqual([d.redundant for d in decisions], [False, False, True])

    def test_in_windows_bounds_are_inclusive(self):
        windows = [(1.0, 2.0), (5.0, 5.0)]
        for t_s, expected in ((0.99, False), (1.0, True), (1.5, True), (2.0, True),
                              (2.01, False), (5.0, True)):
            with self.subTest(t_s=t_s):
                self.assertEqual(in_windows(t_s, windows), expected)
        self.assertFalse(in_windows(1.0, []))


if __name__ == "__main__":
    unittest.main()
