"""Counts from the materialized index and capture conditions from the manifest."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s10_export.domain.summary import capture_summary, count_index

CLASSES = ("arma_de_fuego", "cuchillo", "objeto_no_peligroso")


def row(split, state, gun=0, knife=0):
    return {"split": split, "label_state": state, "video_id": "v",
            "n_arma_de_fuego": str(gun), "n_cuchillo": str(knife), "n_objeto_no_peligroso": "0"}


class CountIndexTest(unittest.TestCase):
    def test_counts_per_split_state_and_class(self):
        rows = [row("train", "positive", gun=2), row("train", "positive", knife=1),
                row("train", "empty"), row("val", "negative"), row("test", "positive", gun=1)]
        counts = count_index(rows, CLASSES)
        self.assertEqual(counts["train"], {
            "images": 3, "label_states": {"positive": 2, "empty": 1, "negative": 0},
            "boxes": {"arma_de_fuego": 2, "cuchillo": 1, "objeto_no_peligroso": 0}})
        self.assertEqual(counts["val"]["label_states"]["negative"], 1)
        self.assertEqual(list(counts), ["train", "val", "test"])

    def test_missing_split_gives_zeros(self):
        counts = count_index([row("train", "empty")], CLASSES)
        self.assertEqual(counts["test"]["images"], 0)


class CaptureSummaryTest(unittest.TestCase):
    def test_only_videos_in_the_dataset(self):
        manifest = [
            {"video_id": "a", "camera_id": "C1", "location_id": "P1", "subject_id": "V1",
             "fps": "25.0", "width": "640", "height": "480"},
            {"video_id": "b", "camera_id": "C2", "location_id": "P2", "subject_id": "V1",
             "fps": "30", "width": "1920", "height": "1080"},
            {"video_id": "z", "camera_id": "C9", "location_id": "P9", "subject_id": "V9",
             "fps": "60", "width": "1", "height": "1"},
        ]
        summary = capture_summary(manifest, {"a", "b", "missing"})
        self.assertEqual(summary["videos"], 2)
        self.assertEqual(summary["missing_in_manifest"], 1)
        self.assertEqual(summary["cameras"], {"C1": 1, "C2": 1})
        self.assertEqual(summary["resolutions"], {"1920x1080": 1, "640x480": 1})
        self.assertEqual(summary["fps"], {"25": 1, "30": 1})
        self.assertEqual(summary["subjects"], {"V1": 2})


if __name__ == "__main__":
    unittest.main()
