"""Domain tests: keep/discard decision and technical flags per frame."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s01_extract.domain.config import ExtractConfig
from ml.data_cleaning.s01_extract.domain.rules import (
    DISCARDED, FLAG_BLURRY, FLAG_DARK, FLAG_SATURATED, KEPT, REASON_BLACK, REASON_CORRUPT,
    REASON_FROZEN, FrameDecision, classify, corrupt_decision,
)

from .helpers import metrics

DEFAULT = ExtractConfig()
CALIBRATED = ExtractConfig(min_sharpness=50.0, min_luma=40.0, max_saturated_pct=20.0)


class DiscardTest(unittest.TestCase):
    def test_healthy_frame_is_kept_without_flags(self):
        self.assertEqual(classify(metrics(), DEFAULT), FrameDecision(KEPT, None, ()))

    def test_black_frame_is_discarded(self):
        decision = classify(metrics(luma_mean=8.0), DEFAULT)
        self.assertEqual((decision.status, decision.discard_reason), (DISCARDED, REASON_BLACK))
        self.assertEqual(classify(metrics(luma_mean=8.1), DEFAULT).status, KEPT)

    def test_bit_identical_frame_is_frozen_by_default(self):
        decision = classify(metrics(diff_prev=0.0), DEFAULT)
        self.assertEqual((decision.status, decision.discard_reason), (DISCARDED, REASON_FROZEN))

    def test_static_scene_with_tiny_motion_is_kept_by_default(self):
        self.assertEqual(classify(metrics(diff_prev=0.3), DEFAULT).status, KEPT)

    def test_frozen_threshold_is_configurable(self):
        cfg = ExtractConfig(frozen_max_diff=0.5)
        self.assertEqual(classify(metrics(diff_prev=0.3), cfg).discard_reason, REASON_FROZEN)

    def test_first_frame_is_never_frozen(self):
        self.assertEqual(classify(metrics(diff_prev=None), DEFAULT).status, KEPT)

    def test_black_wins_over_frozen(self):
        decision = classify(metrics(luma_mean=0.0, diff_prev=0.0), DEFAULT)
        self.assertEqual(decision.discard_reason, REASON_BLACK)

    def test_corrupt_decision(self):
        self.assertEqual(corrupt_decision(), FrameDecision(DISCARDED, REASON_CORRUPT, ()))


class FlagTest(unittest.TestCase):
    def test_no_flags_while_thresholds_are_uncalibrated(self):
        bad = metrics(sharpness=0.0, luma_mean=9.0, saturated_pct=100.0)
        self.assertEqual(classify(bad, DEFAULT).flags, ())

    def test_flag_dont_delete(self):
        bad = metrics(sharpness=1.0, luma_mean=20.0, saturated_pct=50.0)
        decision = classify(bad, CALIBRATED)
        self.assertEqual(decision.status, KEPT)
        self.assertIsNone(decision.discard_reason)
        self.assertEqual(decision.flags, (FLAG_BLURRY, FLAG_DARK, FLAG_SATURATED))

    def test_flags_are_sorted(self):
        decision = classify(metrics(sharpness=1.0, saturated_pct=50.0), CALIBRATED)
        self.assertEqual(decision.flags, tuple(sorted(decision.flags)))

    def test_thresholds_are_strict(self):
        edge = metrics(sharpness=50.0, luma_mean=40.0, saturated_pct=20.0)
        self.assertEqual(classify(edge, CALIBRATED).flags, ())

    def test_each_flag_is_independent(self):
        self.assertEqual(classify(metrics(sharpness=10.0), CALIBRATED).flags, (FLAG_BLURRY,))
        self.assertEqual(classify(metrics(luma_mean=30.0), CALIBRATED).flags, (FLAG_DARK,))
        self.assertEqual(classify(metrics(saturated_pct=21.0), CALIBRATED).flags, (FLAG_SATURATED,))

    def test_discarded_frames_keep_their_flags_for_audit(self):
        decision = classify(metrics(luma_mean=2.0, sharpness=0.0), CALIBRATED)
        self.assertEqual(decision.status, DISCARDED)
        self.assertEqual(decision.flags, (FLAG_BLURRY, FLAG_DARK))


if __name__ == "__main__":
    unittest.main()
