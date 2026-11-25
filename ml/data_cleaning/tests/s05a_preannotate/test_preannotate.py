"""Tests for the pre-annotation use case with fake detectors (no ultralytics needed)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s05a_preannotate.application.preannotate import (
    coco_document, preannotate,
)
from ml.data_cleaning.s05a_preannotate.domain.config import PreannotateConfig
from ml.data_cleaning.s05a_preannotate.domain.errors import PreannotateError
from ml.data_cleaning.s05a_preannotate.domain.proposals import Detection

from .helpers import FakeDetector, index_row, touch_frames

CONFIG = PreannotateConfig.from_dict({
    "confidence": 0.25, "imgsz": 640, "device": None,
    "detectors": {"coco": {"weights": "a.pt"}, "yoloe": {"weights": "b.pt"}}})


class PreannotateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.frames = Path(tmp.name) / "frames"
        self.rows = [index_row("A", 0), index_row("A", 12), index_row("A", 24, status="discarded"),
                     index_row("B", 0, split="val")]
        touch_frames(self.frames, self.rows)
        self.coco = FakeDetector("coco", {
            "A_f00000.jpg": [Detection("cell phone", 0.9, 10, 10, 30, 50),
                             Detection("bottle", 0.1, 0, 0, 5, 5)],
            "B_f00000.jpg": [Detection("umbrella", 0.6, 100, 100, 700, 300)]})
        self.yoloe = FakeDetector("yoloe", {"A_f00000.jpg": [Detection("keys", 0.4, 1, 2, 4, 6)]})

    def run_stage(self, **kwargs):
        return preannotate(self.rows, self.frames, [self.coco, self.yoloe], CONFIG, **kwargs)

    def test_only_kept_frames_are_processed(self):
        result = self.run_stage()
        self.assertEqual([r["frame_id"] for r in result.frames],
                         ["A_f00000", "A_f00012", "B_f00000"])
        self.assertNotIn("A_f00024.jpg", self.coco.calls)

    def test_proposals_from_every_detector_with_subtype(self):
        result = self.run_stage()
        self.assertEqual([(p["frame_id"], p["object"], p["detector"]) for p in result.proposals],
                         [("A_f00000", "celular", "coco"), ("A_f00000", "llaves", "yoloe"),
                          ("B_f00000", "paraguas", "coco")])
        first = result.proposals[0]
        self.assertEqual(first["class_name"], "objeto_no_peligroso")
        self.assertEqual((first["proposal_id"], first["confidence"], first["x_min"], first["width"],
                          first["img_width"], first["split"]),
                         ("p000001", "0.9000", "10.00", "20.00", "640", "train"))
        self.assertEqual(result.proposals[2]["width"], "540.00")  # clipped to the 640 px frame

    def test_frame_rows_count_proposals(self):
        result = self.run_stage()
        self.assertEqual([(r["proposal_count"], r["status"]) for r in result.frames],
                         [("2", "ok"), ("0", "ok"), ("1", "ok")])
        self.assertEqual(result.dropped_low_confidence, 1)

    def test_redundancy_keeps_only_selected_frames(self):
        redundancy = [{"frame_id": "A_f00000", "selected": "true"},
                      {"frame_id": "A_f00012", "selected": "false"},
                      {"frame_id": "B_f00000", "selected": "true"}]
        result = self.run_stage(redundancy_rows=redundancy)
        self.assertEqual([r["frame_id"] for r in result.frames], ["A_f00000", "B_f00000"])
        self.assertEqual(result.not_selected, 1)

    def test_kept_frame_missing_from_redundancy_is_an_error(self):
        with self.assertRaises(ValueError) as ctx:
            self.run_stage(redundancy_rows=[{"frame_id": "A_f00000", "selected": "true"}])
        self.assertIn("A_f00012", str(ctx.exception))

    def test_limit_takes_the_first_frames(self):
        result = self.run_stage(limit=1)
        self.assertEqual([r["frame_id"] for r in result.frames], ["A_f00000"])

    def test_unreadable_frame_is_reported_and_has_no_proposals(self):
        (self.frames / self.rows[1]["rel_path"]).unlink()
        result = self.run_stage()
        self.assertEqual(result.frames[1]["status"], "unreadable")
        self.assertEqual(len(result.failures), 1)
        self.assertIn("A_f00012", result.failures[0])

    def test_coco_document(self):
        result = self.run_stage()
        doc = coco_document(result)
        self.assertEqual(len(doc["categories"]), 13)
        self.assertEqual(doc["categories"][0],
                         {"id": 1, "name": "celular", "supercategory": "objeto_no_peligroso"})
        self.assertEqual([i["file_name"] for i in doc["images"]],
                         ["A/A_f00000.jpg", "A/A_f00012.jpg", "B/B_f00000.jpg"])
        self.assertEqual(doc["images"][0]["frame_id"], "A_f00000")
        ann = doc["annotations"][1]
        self.assertEqual((ann["image_id"], ann["category_id"], ann["bbox"], ann["score"]),
                         (1, 3, [1.0, 2.0, 3.0, 4.0], 0.4))

    def test_ultralytics_is_never_imported(self):
        self.run_stage()
        self.assertNotIn("ultralytics", sys.modules)


SAM3_CONFIG = PreannotateConfig.from_dict({
    "confidence": 0.25, "imgsz": 640, "device": None,
    "detectors": {"yoloe": {"weights": "b.pt"},
                  "sam3": {"weights": "sam3.pt", "objects": ["escoba"]}}})


class Sam3PreannotateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.frames = Path(tmp.name) / "frames"
        self.rows = [index_row("A", 0)]
        touch_frames(self.frames, self.rows)

    def test_sam3_proposals_keep_their_detector(self):
        yoloe = FakeDetector("yoloe", {"A_f00000.jpg": [Detection("keys", 0.4, 1, 2, 4, 6)]})
        sam3 = FakeDetector("sam3", {"A_f00000.jpg": [Detection("broom", 0.6, 0, 0, 9, 90)]})
        result = preannotate(self.rows, self.frames, [yoloe, sam3], SAM3_CONFIG)
        self.assertEqual([(p["object"], p["detector"], p["query"]) for p in result.proposals],
                         [("llaves", "yoloe", "keys"), ("escoba", "sam3", "broom")])

    def test_yoloe_detection_of_an_object_routed_to_sam3_is_an_error(self):
        yoloe = FakeDetector("yoloe", {"A_f00000.jpg": [Detection("broom", 0.6, 0, 0, 9, 90)]})
        with self.assertRaises(PreannotateError):
            preannotate(self.rows, self.frames, [yoloe], SAM3_CONFIG)


if __name__ == "__main__":
    unittest.main()
