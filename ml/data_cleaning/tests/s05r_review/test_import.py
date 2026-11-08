"""Import tests: CVAT COCO exports (zip / json) → reviewed boxes and per-frame review status."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from .helpers import cvat_zip, frame_id, make_proposals, read_csv, read_json, run, write_json

BOX_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "class_name", "object", "x_min",
               "y_min", "width", "height", "img_width", "img_height"]
STATUS_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "reviewed", "n_boxes"]


class ImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        boxes = {frame_id("A", 1): [("celular", [1, 2, 10, 20])],
                 frame_id("B", 0): [("escoba", [5, 5, 4, 4])]}
        frames, proposals = make_proposals(self.base, {"A": 2, "B": 2, "C": 2}, boxes)
        self.batches = self.base / "cvat" / "r1"
        code, _, err = run("export", "--proposals", str(proposals), "--frames-dir", str(frames),
                           "--output-dir", str(self.base / "cvat"), "--version", "r1",
                           "--batch-size", "2")
        self.assertEqual(code, 0, err)
        self.out = self.base / "onp"

    def batch_doc(self, batch: str) -> dict:
        """The exported instances_default.json, as CVAT would hand it back unchanged."""
        return read_json(self.batches / batch / "annotations" / "instances_default.json")

    def cvat_like(self, batch: str) -> dict:
        """A CVAT-style export: other category ids, subfolder file names, extra keys."""
        doc = copy.deepcopy(self.batch_doc(batch))
        remap = {c["id"]: 100 + c["id"] for c in doc["categories"]}
        for cat in doc["categories"]:
            cat["id"] = remap[cat["id"]]
            cat["supercategory"] = ""
        for img in doc["images"]:
            img["file_name"] = f"images/{img['file_name']}"
            img.update({"license": 0, "flickr_url": "", "date_captured": 0})
        for ann in doc["annotations"]:
            ann["category_id"] = remap[ann["category_id"]]
            ann["attributes"] = {"occluded": False, "rotation": 0.0}
        return doc

    def import_(self, *exports: Path, extra: tuple[str, ...] = ()) -> tuple[int, str, str]:
        argv = ["import", "--batches", str(self.batches), "--output-dir", str(self.out),
                "--version", "v1", *extra]
        for path in exports:
            argv += ["--cvat-export", str(path)]
        return run(*argv)

    def test_zip_and_json_happy_path_with_pending_batch(self):
        zip_path = cvat_zip(self.base / "exports" / "task1.zip", self.cvat_like("batch_001"))
        json_path = self.base / "exports" / "task2.json"
        doc = self.batch_doc("batch_002")
        doc["annotations"] = []  # reviewer deleted the false positive
        write_json(json_path, doc)
        code, out, err = self.import_(zip_path, json_path)
        self.assertEqual(code, 0, err)
        root = self.out / "v1"
        columns, boxes = read_csv(root / "reviewed_boxes.csv")
        self.assertEqual(columns, BOX_COLUMNS)
        self.assertEqual(boxes, [{"frame_id": frame_id("A", 1), "video_id": "A", "split": "train",
                                  "batch_id": "batch_001", "class_name": "objeto_no_peligroso",
                                  "object": "celular", "x_min": "1.00", "y_min": "2.00",
                                  "width": "10.00", "height": "20.00", "img_width": "64",
                                  "img_height": "48"}])
        columns, status = read_csv(root / "review_status.csv")
        self.assertEqual(columns, STATUS_COLUMNS)
        self.assertEqual([(r["batch_id"], r["reviewed"], r["n_boxes"]) for r in status],
                         [("batch_001", "true", "0"), ("batch_001", "true", "1"),
                          ("batch_002", "true", "0"), ("batch_002", "true", "0"),
                          ("batch_003", "false", ""), ("batch_003", "false", "")])
        meta = read_json(root / "meta.json")
        self.assertEqual(meta["version"], "v1")
        self.assertEqual(meta["counts"]["reviewed_frames"], 4)
        self.assertEqual(meta["counts"]["pending_frames"], 2)
        self.assertEqual(meta["counts"]["boxes_by_object"], {"celular": 1})
        self.assertEqual(meta["counts"]["batches"]["batch_001"], {"frames": 2, "boxes": 1})
        self.assertEqual(meta["counts"]["pending_batches"], ["batch_003"])
        self.assertEqual(len(meta["inputs"]["cvat_exports"]), 2)
        self.assertIn("reviewed frames: 4", out)

    def test_boxes_are_clipped(self):
        doc = self.batch_doc("batch_001")
        doc["annotations"][0]["bbox"] = [-4, 40, 20, 30]
        path = write_json_path(self.base / "e.json", doc)
        self.assertEqual(self.import_(path)[0], 0)
        _, boxes = read_csv(self.out / "v1" / "reviewed_boxes.csv")
        self.assertEqual([boxes[0][k] for k in ("x_min", "y_min", "width", "height")],
                         ["0.00", "40.00", "16.00", "8.00"])

    def test_unknown_category_exits_2(self):
        doc = self.batch_doc("batch_001")
        doc["categories"][0]["name"] = "pistola"
        self.assert_refused(write_json_path(self.base / "e.json", doc), "pistola")

    def test_image_not_in_batches_exits_2(self):
        doc = self.batch_doc("batch_001")
        doc["images"][0]["file_name"] = "Z_f00000.jpg"
        self.assert_refused(write_json_path(self.base / "e.json", doc), "Z_f00000")

    def test_export_spanning_two_batches_exits_2(self):
        doc = self.batch_doc("batch_001")
        other = self.batch_doc("batch_002")["images"][0]
        doc["images"].append({**other, "id": 99})
        self.assert_refused(write_json_path(self.base / "e.json", doc), "more than one batch")

    def test_export_missing_frames_of_its_batch_exits_2(self):
        doc = self.batch_doc("batch_001")
        doc["images"] = doc["images"][1:]
        doc["annotations"] = [a for a in doc["annotations"] if a["image_id"] != 1]
        self.assert_refused(write_json_path(self.base / "e.json", doc), frame_id("A", 0))

    def test_same_batch_twice_exits_2(self):
        first = write_json_path(self.base / "e1.json", self.batch_doc("batch_001"))
        second = cvat_zip(self.base / "e2.zip", self.batch_doc("batch_001"))
        self.assert_refused([first, second], "batch_001 is imported twice")

    def test_non_positive_bbox_exits_2(self):
        doc = self.batch_doc("batch_001")
        doc["annotations"][0]["bbox"] = [1, 1, 0, 4]
        self.assert_refused(write_json_path(self.base / "e.json", doc), "non-positive")

    def test_zip_without_instances_exits_2(self):
        path = cvat_zip(self.base / "e.zip", self.batch_doc("batch_001"), member="other.json")
        self.assert_refused(path, "annotations/instances_")

    def test_existing_version_needs_overwrite(self):
        path = write_json_path(self.base / "e.json", self.batch_doc("batch_001"))
        self.assertEqual(self.import_(path)[0], 0)
        code, _, err = self.import_(path)
        self.assertEqual(code, 2)
        self.assertIn("already exists; pass --overwrite", err)
        self.assertEqual(self.import_(path, extra=("--overwrite",))[0], 0)

    def test_output_inside_batches_dir_is_refused(self):
        path = write_json_path(self.base / "e.json", self.batch_doc("batch_001"))
        code, _, err = run("import", "--batches", str(self.batches), "--cvat-export", str(path),
                           "--output-dir", str(self.batches / "x"))
        self.assertEqual(code, 2)
        self.assertIn("inside the batches dir", err)

    def assert_refused(self, exports, message: str) -> None:
        exports = exports if isinstance(exports, list) else [exports]
        code, _, err = self.import_(*exports)
        self.assertEqual(code, 2, err)
        self.assertIn(message, err)
        self.assertFalse(self.out.exists())


def write_json_path(path: Path, data: dict) -> Path:
    write_json(path, data)
    return path


if __name__ == "__main__":
    unittest.main()
