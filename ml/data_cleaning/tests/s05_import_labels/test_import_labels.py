"""Use-case tests: kept frames → label states and box rows, through a fake label reader."""

from __future__ import annotations

import unittest
from pathlib import Path

from ml.data_cleaning.s05_import_labels.application.import_labels import (
    BOX_COLUMNS, FRAME_COLUMNS, build_meta, import_labels, summary_lines,
)
from ml.data_cleaning.s05_import_labels.domain.errors import ImportLabelsError

from .helpers import FakeReader, document, index_row, manifest_row, onp_review, profile

ROOT = Path("/raw")
GUN = "PAH1_C1_P1_V1_HB_1"
EMPTY_VIDEO = "N1_C1_P1_V1_HB_1"


class ImportLabelsTest(unittest.TestCase):
    def run_import(self, index, documents, manifest=None, prof=None):
        manifest = manifest or [manifest_row(GUN), manifest_row(EMPTY_VIDEO, "No_Gun", "sin_objeto")]
        self.reader = FakeReader(documents)
        return import_labels(index, manifest, ROOT, prof or profile(), self.reader,
                             onp=onp_review(index))

    def test_offset_maps_source_frame_to_image_id(self):
        doc = document({1: (640, 480), 13: (640, 480)}, [(13, [10, 20, 30, 40])])
        result = self.run_import([index_row(GUN, 0), index_row(GUN, 12)], {GUN: doc})
        states = {r["frame_id"]: r["label_state"] for r in result.frames}
        self.assertEqual(states, {f"{GUN}_f00000": "empty", f"{GUN}_f00012": "positive"})
        (only,) = result.boxes
        self.assertEqual(only["frame_id"], f"{GUN}_f00012")
        self.assertEqual(self.reader.calls, [ROOT / "Handgun" / GUN / "label.json"])

    def test_offset_zero(self):
        doc = document({12: (640, 480)}, [(12, [10, 20, 30, 40])])
        result = self.run_import([index_row(GUN, 12)], {GUN: doc}, prof=profile(frame_id_offset=0))
        self.assertEqual(result.frames[0]["label_state"], "positive")

    def test_box_row_values(self):
        doc = document({1: (640, 480)}, [(1, [630.123, 10, 20, 5])])
        result = self.run_import([index_row(GUN, 0, split="val")], {GUN: doc})
        self.assertEqual(result.boxes, [{
            "box_id": f"{GUN}_f00000_b00", "frame_id": f"{GUN}_f00000", "video_id": GUN,
            "split": "val", "class_name": "arma_de_fuego", "x_min": "630.12", "y_min": "10.00",
            "width": "9.88", "height": "5.00", "img_width": "640", "img_height": "480",
            "source_annotation_id": "1", "clipped": "true", "box_source": "native",
            "original_class": "Handgun",
        }])
        self.assertEqual(result.frames[0], {
            "frame_id": f"{GUN}_f00000", "video_id": GUN, "split": "val",
            "category": "arma_de_fuego", "label_state": "positive", "box_count": "1",
            "source": "coco:label.json", "exclusion_reason": "",
        })
        self.assertEqual((result.clipped, result.dropped), (1, 0))

    def test_scaled_to_frame_size(self):
        doc = document({1: (640, 480)}, [(1, [64, 48, 32, 24])])
        result = self.run_import([index_row(GUN, 0, width=1920, height=1080)], {GUN: doc})
        box = result.boxes[0]
        self.assertEqual((box["x_min"], box["y_min"], box["width"], box["height"]),
                         ("192.00", "108.00", "96.00", "54.00"))
        self.assertEqual(result.scaled_frames, 1)

    def test_native_space_does_not_scale(self):
        doc = document({1: (640, 480)}, [(1, [64, 48, 32, 24])])
        result = self.run_import([index_row(GUN, 0, width=1920, height=1080)], {GUN: doc},
                                 prof=profile(coordinate_space="native"))
        self.assertEqual(result.boxes[0]["x_min"], "64.00")
        self.assertEqual(result.scaled_frames, 0)

    def test_zero_area_box_dropped_and_counted(self):
        doc = document({1: (640, 480)}, [(1, [700, 10, 20, 20])])
        result = self.run_import([index_row(GUN, 0)], {GUN: doc})
        self.assertEqual(result.boxes, [])
        self.assertEqual((result.frames[0]["label_state"], result.frames[0]["box_count"]),
                         ("empty", "0"))
        self.assertEqual(result.dropped, 1)

    def test_class_not_resolving_to_labeled_category_is_error(self):
        for name in ("No_Gun", "Rifle"):
            with self.subTest(name=name):
                doc = document({1: (640, 480)}, [(1, [1, 1, 5, 5])], name=name)
                result = self.run_import([index_row(GUN, 0)], {GUN: doc})
                self.assertEqual(result.boxes, [])
                self.assertEqual(len(result.errors), 1)
                self.assertIn(name, result.errors[0])

    def test_negative_unlabeled_missing(self):
        knife = "PAK1_C1_P1_V1_KN_1"
        manifest = [manifest_row(GUN), manifest_row(EMPTY_VIDEO, "No_Gun", "sin_objeto"),
                    manifest_row(knife, "Knife", "cuchillo")]
        index = [index_row(EMPTY_VIDEO, 0, category="sin_objeto"),
                 index_row(knife, 0, category="cuchillo"), index_row(GUN, 24)]
        doc = document({1: (640, 480)}, [])
        result = self.run_import(index, {GUN: doc}, manifest=manifest)
        rows = {r["video_id"]: r for r in result.frames}
        self.assertEqual((rows[EMPTY_VIDEO]["label_state"], rows[EMPTY_VIDEO]["source"]),
                         ("negative", ""))
        self.assertEqual((rows[knife]["label_state"], rows[knife]["source"]), ("unlabeled", ""))
        self.assertEqual(rows[GUN]["label_state"], "missing_in_labels")
        self.assertEqual(len(result.errors), 1)
        self.assertIn("image_id 25", result.errors[0])

    def test_only_kept_frames(self):
        index = [index_row(GUN, 0), index_row(GUN, 12, status="discarded")]
        result = self.run_import(index, {GUN: document({1: (640, 480), 13: (640, 480)}, [])})
        self.assertEqual([r["frame_id"] for r in result.frames], [f"{GUN}_f00000"])

    def test_label_file_read_once_per_video(self):
        index = [index_row(GUN, 0), index_row(GUN, 12)]
        self.run_import(index, {GUN: document({1: (640, 480), 13: (640, 480)}, [])})
        self.assertEqual(len(self.reader.calls), 1)

    def test_video_missing_from_manifest_is_invalid(self):
        with self.assertRaises(ImportLabelsError):
            self.run_import([index_row("ghost", 0)], {}, manifest=[manifest_row(GUN)])

    def test_profile_without_labels_is_invalid(self):
        data = profile().to_dict()
        data["labels"] = None
        from ml.data_cleaning.common.profile import DatasetProfile
        with self.assertRaises(ImportLabelsError):
            self.run_import([index_row(GUN, 0)], {}, prof=DatasetProfile.from_dict(data))

    def test_columns(self):
        self.assertEqual(FRAME_COLUMNS, ["frame_id", "video_id", "split", "category",
                                         "label_state", "box_count", "source",
                                     "exclusion_reason"])
        self.assertEqual(BOX_COLUMNS, ["box_id", "frame_id", "video_id", "split", "class_name",
                                       "x_min", "y_min", "width", "height", "img_width",
                                       "img_height", "source_annotation_id", "clipped",
                                       "box_source", "original_class"])


class SummaryAndMetaTest(unittest.TestCase):
    def setUp(self):
        index = [index_row(GUN, 0), index_row(GUN, 12, split="test"),
                 index_row(EMPTY_VIDEO, 0, category="sin_objeto")]
        doc = document({1: (640, 480), 13: (640, 480)}, [(13, [-4, 1, 10, 10])])
        manifest = [manifest_row(GUN), manifest_row(EMPTY_VIDEO, "No_Gun", "sin_objeto")]
        self.result = import_labels(index, manifest, ROOT, profile(), FakeReader({GUN: doc}),
                                    onp=onp_review(index))

    def test_summary_lines(self):
        text = "\n".join(summary_lines(self.result))
        for fragment in ("3 kept frames in 2 videos", "positive 1", "empty 1", "negative 1",
                         "arma_de_fuego 1", "split test:", "clipped 1", "dropped 0",
                         "errors: 0"):
            self.assertIn(fragment, text)

    def test_meta(self):
        meta = build_meta(self.result, profile(), "v1", "2026-10-20T00:00:00Z")
        self.assertEqual(meta["version"], "v1")
        self.assertEqual(meta["profile"], "uclm")
        self.assertEqual(meta["created_at"], "2026-10-20T00:00:00Z")
        self.assertEqual(meta["labels"]["coordinate_space"], "declared_image_size")
        self.assertEqual(meta["labels"]["frame_id_offset"], 1)
        self.assertEqual(meta["inputs"], {"kept_frames": 3, "videos": 2, "label_files": 1,
                                          "onp_review": "onp/v1", "onp_reviewed_frames": 3})
        self.assertEqual(meta["label_states"]["positive"], 1)
        self.assertEqual(meta["classes"], {"arma_de_fuego": 1})
        self.assertEqual(meta["boxes"]["clipped"], 1)
        self.assertEqual(meta["per_split"]["test"]["boxes"], 1)
        self.assertEqual(meta["errors"], 0)


if __name__ == "__main__":
    unittest.main()
