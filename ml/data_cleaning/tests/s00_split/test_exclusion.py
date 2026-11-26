"""Split tests: excluded manifest rows stay visible, also against a frozen test set."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_split.application.assign_splits import assign_splits, summary_lines
from ml.data_cleaning.s00_split.domain.errors import SplitError

from .helpers import balanced_rows, config, row


def long_gun(video_id: str, location: str) -> dict:
    return row(video_id, location, "", status="excluded", exclusion_reason="long_firearm")


class ExcludedVideosTest(unittest.TestCase):
    def test_excluded_videos_are_never_assigned_and_are_counted_by_reason(self):
        result = assign_splits(balanced_rows() + [long_gun("P2_long", "P2")], config())
        self.assertNotIn("P2_long", {r["video_id"] for r in result.rows})
        self.assertIn("excluded by reason: {'long_firearm': 1}", summary_lines(result))

    def test_no_reason_line_without_excluded_videos(self):
        lines = summary_lines(assign_splits(balanced_rows(), config()))
        self.assertFalse([line for line in lines if line.startswith("excluded by reason")])

    def test_frozen_test_holding_an_excluded_video_fails_and_says_why(self):
        frozen = [{"video_id": v, "sha256": f"h-{v}"}
                  for v in ("P2_gun", "P2_long", "P2_neg")]
        with self.assertRaises(SplitError) as ctx:
            assign_splits(balanced_rows() + [long_gun("P2_long", "P2")], config(frozen))
        message = str(ctx.exception)
        self.assertIn("missing or changed: ['P2_long']", message)
        self.assertIn("excluded in the manifest: long_firearm ['P2_long']", message)
        self.assertIn("--unfreeze", message)


if __name__ == "__main__":
    unittest.main()
