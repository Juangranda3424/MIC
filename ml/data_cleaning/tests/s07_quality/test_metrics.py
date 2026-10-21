"""Domain metric tests on small synthetic records."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s07_quality.domain import metrics as m

from .helpers import box, frame


class DistributionTest(unittest.TestCase):
    def test_stats_of_values(self):
        stats = m.distribution([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(stats["count"], 4)
        self.assertAlmostEqual(stats["mean"], 2.5)
        self.assertAlmostEqual(stats["std"], 1.118, places=3)
        self.assertEqual((stats["min"], stats["max"]), (1.0, 4.0))
        self.assertAlmostEqual(stats["p50"], 2.5)

    def test_empty_values_give_count_zero_and_nulls(self):
        stats = m.distribution([])
        self.assertEqual(stats["count"], 0)
        self.assertIsNone(stats["mean"])

    def test_group_distribution_by_key(self):
        groups = m.group_distribution([("a", 1.0), ("b", 3.0), ("a", 3.0)])
        self.assertEqual(sorted(groups), ["a", "b"])
        self.assertAlmostEqual(groups["a"]["mean"], 2.0)


class CoverageTest(unittest.TestCase):
    def test_frames_videos_boxes_per_value_and_split(self):
        frames = [frame("a_f0", "a", camera_id="C1"), frame("a_f1", "a", camera_id="C1",
                                                             selected=False),
                  frame("b_f0", "b", split="val", camera_id="C2", label_state="negative",
                        box_count=0, category="sin_objeto")]
        boxes = [box("a_f0"), box("a_f1")]
        cov = m.coverage(frames, boxes, "camera_id")
        self.assertEqual(cov["C1"]["train"],
                         {"frames": 2, "videos": 1, "boxes": 2, "selected_frames": 1})
        self.assertEqual(cov["C2"]["val"]["boxes"], 0)
        self.assertEqual(cov["C1"]["all"]["frames"], 2)
        self.assertNotIn("val", cov["C1"])

    def test_blank_value_reported_as_unknown(self):
        cov = m.coverage([frame(environment="")], [], "environment")
        self.assertEqual(list(cov), ["(blank)"])


class SufficiencyTest(unittest.TestCase):
    def test_images_instances_and_gap_on_train(self):
        frames = [frame("a_f0", "a"), frame("a_f1", "a", selected=False),
                  frame("b_f0", "b", split="val")]
        boxes = [box("a_f0"), box("a_f0", x=100), box("a_f1"), box("b_f0", split="val")]
        result = m.class_sufficiency(frames, boxes, min_images=3, min_instances=2)
        gun = result["arma_de_fuego"]
        self.assertEqual(gun["per_split"]["train"],
                         {"images": 2, "instances": 3, "selected_images": 1,
                          "selected_instances": 2})
        self.assertEqual(gun["per_split"]["test"]["images"], 0)
        self.assertEqual((gun["gap_images"], gun["gap_instances"]), (1, 0))

    def test_category_without_boxes_is_listed_with_full_gap(self):
        frames = [frame(category="cuchillo", label_state="empty", box_count=0)]
        result = m.class_sufficiency(frames, [], min_images=10, min_instances=20)
        self.assertEqual(result["cuchillo"]["gap_images"], 10)
        self.assertNotIn("sin_objeto", result)


class BackgroundShareTest(unittest.TestCase):
    def test_share_per_split_and_range(self):
        frames = [frame("a"), frame("b", label_state="empty", box_count=0),
                  frame("c", label_state="negative", box_count=0, selected=False),
                  frame("d", split="val")]
        share = m.background_share(frames, min_pct=0.0, max_pct=10.0)
        self.assertEqual(share["train"]["background"], 2)
        self.assertAlmostEqual(share["train"]["pct"], 66.667, places=2)
        self.assertFalse(share["train"]["in_range"])
        self.assertAlmostEqual(share["train"]["selected_pct"], 50.0)
        self.assertTrue(share["val"]["in_range"])
        self.assertEqual(share["test"], {"frames": 0, "background": 0, "pct": None,
                                         "selected_frames": 0, "selected_background": 0,
                                         "selected_pct": None, "in_range": None})


class BoxGeometryTest(unittest.TestCase):
    def test_relative_area_tiny_and_heatmap(self):
        boxes = [box(x=0, y=0, width=64, height=48),            # 1 % area, centre cell (0, 0)
                 box(x=600, y=440, width=20, height=20),        # tiny, centre bottom right
                 box(split="val", x=300, y=220, width=40, height=40)]
        geo = m.box_geometry(boxes, min_side_px=32, imgsz=None, grid=10)
        self.assertEqual(geo["count"], 3)
        self.assertEqual(geo["tiny"]["count"], 1)
        self.assertAlmostEqual(geo["tiny"]["pct"], 33.333, places=2)
        heat = geo["per_split"]["train"]["heatmap"]
        self.assertEqual(len(heat), 10)
        self.assertEqual(heat[0][0], 1)
        self.assertEqual(heat[9][9], 1)
        self.assertEqual(sum(map(sum, heat)), 2)
        self.assertEqual(sum(b["count"] for b in geo["histogram"]), 3)
        self.assertAlmostEqual(geo["relative_area"]["max"], 0.01)

    def test_tiny_measured_at_training_size(self):
        # 40 px side on a 1920 frame is 13 px after resizing to 640: tiny.
        big = box(width=40, height=40, img_width=1920, img_height=1080)
        self.assertEqual(m.box_geometry([big], 32, imgsz=640)["tiny"]["count"], 1)
        self.assertEqual(m.box_geometry([big], 32, imgsz=None)["tiny"]["count"], 0)

    def test_relative_area_limit_marks_tiny(self):
        small = box(width=40, height=40)  # 0.52 % of the frame
        self.assertEqual(m.box_geometry([small], 32, None, max_relative_area=0.01)
                         ["tiny"]["count"], 1)

    def test_no_boxes(self):
        geo = m.box_geometry([], 32, None)
        self.assertEqual((geo["count"], geo["tiny"]["pct"]), (0, None))


class LightingTest(unittest.TestCase):
    def test_between_frames_and_between_videos(self):
        frames = [frame("a0", "a", luma_mean=100), frame("a1", "a", luma_mean=110),
                  frame("b0", "b", luma_mean=50, camera_id="C2"),
                  frame("c0", "c", split="val", luma_mean=None)]
        light = m.lighting(frames)
        self.assertEqual(light["overall"]["count"], 3)
        self.assertAlmostEqual(light["between_videos"]["all"]["std"], 27.5)  # means 105, 50
        self.assertAlmostEqual(light["within_video_std_mean"], 5.0)
        self.assertAlmostEqual(light["per_camera"]["C2"]["mean"], 50.0)
        self.assertEqual(light["per_split"]["val"]["count"], 0)


class IntegrityTest(unittest.TestCase):
    def test_box_checks(self):
        frames = [frame("a", box_count=2), frame("b", box_count=0, label_state="empty")]
        boxes = [box("a"), box("a", x=620, width=40), box("ghost")]
        self.assertEqual(m.unknown_box_frames(frames, boxes), ["ghost"])
        self.assertEqual(m.out_of_bounds_boxes(boxes), ["a"])
        self.assertEqual(m.box_count_mismatches(frames, boxes), [])
        frames[1] = frame("b", box_count=1, label_state="positive")
        self.assertEqual(m.box_count_mismatches(frames, boxes), ["b"])

    def test_label_state_errors(self):
        frames = [frame("a", label_state="unlabeled"), frame("b", label_state="missing_in_labels"),
                  frame("c")]
        self.assertEqual(m.frames_in_state(frames, "unlabeled"), ["a"])

    def test_summary_counts_errors_and_keeps_examples(self):
        summary = m.integrity_summary({"missing_files": [f"f{i}" for i in range(12)],
                                       "out_of_bounds_boxes": []},
                                      discarded={"black": 3})
        self.assertEqual(summary["total_errors"], 12)
        self.assertEqual(summary["errors"]["missing_files"], 12)
        self.assertEqual(len(summary["examples"]["missing_files"]), 10)
        self.assertEqual(summary["discarded_by_reason"], {"black": 3})


if __name__ == "__main__":
    unittest.main()
