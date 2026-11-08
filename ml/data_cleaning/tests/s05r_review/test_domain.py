"""Domain tests: batch planning (whole videos, oversized split, determinism) and box clipping."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s05r_review.domain.batching import plan_batches
from ml.data_cleaning.s05r_review.domain.boxes import clip_box
from ml.data_cleaning.s05r_review.domain.errors import ReviewError


def frames(**videos: int) -> list[tuple[str, str]]:
    return [(video, f"{video}_f{i:05d}") for video, count in videos.items() for i in range(count)]


def video_sets(batches: list[list[str]]) -> list[list[str]]:
    return [sorted({fid.split("_f")[0] for fid in batch}) for batch in batches]


class PlanBatchesTest(unittest.TestCase):
    def test_packs_whole_videos(self):
        batches = plan_batches(frames(A=3, B=2, C=4), 5)
        self.assertEqual(video_sets(batches), [["A", "B"], ["C"]])
        self.assertEqual([len(b) for b in batches], [5, 4])

    def test_next_video_that_does_not_fit_starts_a_new_batch(self):
        batches = plan_batches(frames(A=3, B=3, C=2), 5)
        self.assertEqual(video_sets(batches), [["A"], ["B", "C"]])

    def test_oversized_video_is_split_across_consecutive_batches(self):
        batches = plan_batches(frames(A=2, B=7, C=2), 3)
        self.assertEqual([len(b) for b in batches], [2, 3, 3, 3])
        self.assertEqual(batches[1], [f"B_f{i:05d}" for i in range(3)])
        self.assertEqual(batches[2], [f"B_f{i:05d}" for i in range(3, 6)])
        self.assertEqual(batches[3], ["B_f00006", "C_f00000", "C_f00001"])

    def test_order_is_deterministic(self):
        items = frames(C=2, A=3, B=1)
        self.assertEqual(plan_batches(items, 4), plan_batches(list(reversed(items)), 4))
        self.assertEqual(plan_batches(items, 4)[0], ["A_f00000", "A_f00001", "A_f00002", "B_f00000"])

    def test_every_frame_once(self):
        items = frames(A=5, B=11, C=1, D=4)
        flat = [fid for batch in plan_batches(items, 4) for fid in batch]
        self.assertEqual(sorted(flat), sorted(fid for _, fid in items))

    def test_empty_and_bad_size(self):
        self.assertEqual(plan_batches([], 3), [])
        with self.assertRaises(ValueError):
            plan_batches(frames(A=1), 0)


class ClipBoxTest(unittest.TestCase):
    def test_inside_box_unchanged(self):
        self.assertEqual(clip_box([1, 2, 10, 20], 64, 48), (1, 2, 10, 20))

    def test_clips_to_image(self):
        self.assertEqual(clip_box([-5, 10, 20, 100], 64, 48), (0, 10, 15, 38))

    def test_box_outside_image_is_dropped(self):
        self.assertIsNone(clip_box([70, 10, 5, 5], 64, 48))

    def test_non_positive_size_is_an_error(self):
        for bbox in ([1, 1, 0, 5], [1, 1, 5, -2]):
            with self.assertRaises(ReviewError):
                clip_box(bbox, 64, 48)

    def test_malformed_bbox_is_an_error(self):
        for bbox in ([1, 1, 5], [1, "a", 5, 5], [1, float("nan"), 5, 5], None):
            with self.assertRaises(ReviewError):
                clip_box(bbox, 64, 48)


if __name__ == "__main__":
    unittest.main()
