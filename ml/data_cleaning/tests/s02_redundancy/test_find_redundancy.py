"""Application tests: redundancy index rows, report-only vs apply, failures and summary."""

from __future__ import annotations

import unittest
from pathlib import Path

from ml.data_cleaning.s02_redundancy.application.find_redundancy import (
    OUTPUT_COLUMNS, find_redundancy, summary_lines,
)
from ml.data_cleaning.s02_redundancy.domain.config import RedundancyConfig

from .helpers import FakeLoader, index_row, scene

FRAMES_DIR = Path("/frames")


def two_videos():
    """v1: three copies of one scene (b sharpest) then a new scene; v2: two distinct scenes.

    A discarded frame and a test-split frame are included.
    """
    rows = [
        index_row("v1_f3", "v1", 3, sharpness=1.0),
        index_row("v1_f0", "v1", 0, sharpness=5.0),
        index_row("v1_f1", "v1", 1, sharpness=50.0),
        index_row("v1_f2", "v1", 2, sharpness=20.0),
        index_row("v1_fx", "v1", 9, status="discarded"),
        index_row("v2_f0", "v2", 0, split="test"),
        index_row("v2_f1", "v2", 1, split="test"),
    ]
    images = {"v1_f0.jpg": scene(1), "v1_f1.jpg": scene(1), "v1_f2.jpg": scene(1),
              "v1_f3.jpg": scene(2), "v2_f0.jpg": scene(3), "v2_f1.jpg": scene(4)}
    return rows, FakeLoader(images)


class FindRedundancyTest(unittest.TestCase):
    def test_rows_cover_kept_frames_in_frame_order(self):
        rows, loader = two_videos()
        result = find_redundancy(rows, FRAMES_DIR, RedundancyConfig(), loader)
        self.assertEqual([r["frame_id"] for r in result.rows],
                         ["v1_f0", "v1_f1", "v1_f2", "v1_f3", "v2_f0", "v2_f1"])
        self.assertEqual(list(result.rows[0]), OUTPUT_COLUMNS)
        self.assertEqual([r["group_id"] for r in result.rows],
                         ["v1_g0000", "v1_g0000", "v1_g0000", "v1_g0001", "v2_g0000",
                          "v2_g0001"])
        self.assertEqual(result.failures, [])
        self.assertEqual(loader.calls[0], (FRAMES_DIR / "v1/v1_f0.jpg", 128))

    def test_values_of_a_group(self):
        rows, loader = two_videos()
        first = find_redundancy(rows, FRAMES_DIR, RedundancyConfig(), loader).rows[0]
        self.assertEqual(first, {
            "frame_id": "v1_f0", "video_id": "v1", "split": "train", "group_id": "v1_g0000",
            "representative_frame_id": "v1_f1", "is_representative": "false",
            "hamming_to_rep": "0", "mse_to_rep": "0.000", "in_event_window": "false",
            "redundant": "true", "reason": "near_duplicate", "selected": "true",
        })

    def test_report_only_selects_everything_and_apply_drops_redundant(self):
        rows, loader = two_videos()
        report = find_redundancy(rows, FRAMES_DIR, RedundancyConfig(), loader).rows
        self.assertEqual({r["selected"] for r in report}, {"true"})
        applied = find_redundancy(rows, FRAMES_DIR, RedundancyConfig(apply=True), loader).rows
        self.assertEqual([r["selected"] for r in applied],
                         ["false", "true", "false", "true", "true", "true"])
        self.assertEqual([r["redundant"] for r in report], [r["redundant"] for r in applied])

    def test_event_windows_protect_frames_of_their_video_only(self):
        rows, loader = two_videos()
        # v1_f0 is at t=0.000 and v1_f2 at t=0.080 (25 fps fixture).
        windows = {"v1": [(0.07, 0.09)], "other": [(0.0, 99.0)]}
        result = find_redundancy(rows, FRAMES_DIR, RedundancyConfig(), loader, windows)
        flags = {r["frame_id"]: (r["in_event_window"], r["redundant"], r["reason"])
                 for r in result.rows}
        self.assertEqual(flags["v1_f2"], ("true", "false", ""))
        self.assertEqual(flags["v1_f0"], ("false", "true", "near_duplicate"))
        self.assertEqual(result.protected, 1)

    def test_unreadable_frame_is_its_own_group_and_a_failure(self):
        rows, loader = two_videos()
        loader.images["v1_f1.jpg"] = None
        result = find_redundancy(rows, FRAMES_DIR, RedundancyConfig(), loader)
        by_id = {r["frame_id"]: r for r in result.rows}
        self.assertEqual(len(result.rows), 6)
        self.assertEqual(len(result.failures), 1)
        self.assertIn("v1_f1", result.failures[0])
        broken = by_id["v1_f1"]
        self.assertEqual((broken["is_representative"], broken["redundant"],
                          broken["hamming_to_rep"], broken["mse_to_rep"]),
                         ("true", "false", "", ""))
        # The run is cut there: f0 and f2 are separate groups.
        self.assertEqual(len({by_id[f]["group_id"] for f in ("v1_f0", "v1_f1", "v1_f2")}), 3)


class SummaryTest(unittest.TestCase):
    def test_summary_lines(self):
        rows, loader = two_videos()
        result = find_redundancy(rows, FRAMES_DIR, RedundancyConfig(), loader)
        text = "\n".join(summary_lines(result, RedundancyConfig()))
        self.assertIn("6 kept frames in 2 videos, 4 groups, 2 redundant (33.3%)", text)
        self.assertIn("split train: 4 frames, 2 groups, 2 redundant (50.0%)", text)
        self.assertIn("split test: 2 frames, 2 groups, 0 redundant (0.0%)", text)
        self.assertIn("v1: 2/4 (50.0%)", text)
        self.assertIn("event windows: none provided", text)
        self.assertIn("apply: off", text)

    def test_summary_with_windows_and_apply(self):
        rows, loader = two_videos()
        config = RedundancyConfig(apply=True)
        result = find_redundancy(rows, FRAMES_DIR, config, loader, {"v1": [(0.0, 0.0)]})
        text = "\n".join(summary_lines(result, config))
        self.assertIn("event windows: 1 windows on 1 videos, 1 frames protected", text)
        self.assertIn("apply: on", text)

    def test_summary_of_an_empty_index(self):
        result = find_redundancy([], FRAMES_DIR, RedundancyConfig(), FakeLoader({}))
        self.assertIn("0 kept frames in 0 videos, 0 groups, 0 redundant (0.0%)",
                      "\n".join(summary_lines(result, RedundancyConfig())))


if __name__ == "__main__":
    unittest.main()
