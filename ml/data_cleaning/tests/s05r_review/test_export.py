"""Export tests: CVAT batches (images, COCO 1.0 shape, labels.json, batches.csv, meta) and guards."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.common.onp_objects import ONP_OBJECTS

from .helpers import CATEGORY_IDS, frame_id, make_proposals, read_csv, read_json, run, write_json


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        # Unsorted on purpose: batches follow video_id order.
        self.boxes = {frame_id("B", 0): [("celular", [1, 2, 10, 20]), ("escoba", [5, 5, 4, 4])],
                      frame_id("A", 2): [("tripode", [0, 0, 8, 8])]}
        self.frames, self.proposals = make_proposals(self.base, {"C": 2, "B": 2, "A": 3},
                                                     self.boxes)
        self.out = self.base / "cvat"

    def export(self, *extra: str) -> tuple[int, str, str]:
        return run("export", "--proposals", str(self.proposals), "--frames-dir", str(self.frames),
                   "--output-dir", str(self.out), "--version", "r1", "--batch-size", "5", *extra)

    def test_writes_batches(self):
        code, out, err = self.export()
        self.assertEqual(code, 0, err)
        root = self.out / "r1"
        self.assertEqual(sorted(p.name for p in root.iterdir()),
                         ["HOW_TO_REVIEW.md", "batch_001", "batch_002", "batches.csv",
                          "labels.json", "meta.json"])
        images = sorted(p.name for p in (root / "batch_001" / "images").iterdir())
        self.assertEqual(images, sorted(f"{frame_id(v, i)}.jpg" for v, n in (("A", 3), ("B", 2))
                                        for i in range(n)))
        self.assertEqual(sorted(p.name for p in (root / "batch_002" / "images").iterdir()),
                         [f"{frame_id('C', 0)}.jpg", f"{frame_id('C', 1)}.jpg"])
        source = self.frames / "A" / f"{frame_id('A', 0)}.jpg"
        self.assertEqual((root / "batch_001" / "images" / source.name).read_bytes(),
                         source.read_bytes())
        self.assertIn("batch_001", out)

    def test_cvat_coco_shape(self):
        self.assertEqual(self.export()[0], 0)
        doc = read_json(self.out / "r1" / "batch_001" / "annotations" / "instances_default.json")
        self.assertEqual([c["name"] for c in doc["categories"]], [o.key for o in ONP_OBJECTS])
        self.assertEqual([c["id"] for c in doc["categories"]], list(range(1, 15)))
        self.assertEqual([img["id"] for img in doc["images"]], [1, 2, 3, 4, 5])
        self.assertEqual(doc["images"][0], {"id": 1, "file_name": f"{frame_id('A', 0)}.jpg",
                                            "width": 64, "height": 48})
        self.assertEqual(len(doc["annotations"]), 3)
        by_image = {img["id"]: img["file_name"] for img in doc["images"]}
        first = doc["annotations"][0]
        self.assertEqual(set(first), {"id", "image_id", "category_id", "segmentation", "area",
                                      "bbox", "iscrowd"})
        self.assertEqual(by_image[first["image_id"]], f"{frame_id('A', 2)}.jpg")
        self.assertEqual(first["category_id"], CATEGORY_IDS["tripode"])
        self.assertEqual((first["segmentation"], first["iscrowd"], first["area"]), ([], 0, 64))
        self.assertEqual([a["id"] for a in doc["annotations"]], [1, 2, 3])
        empty = read_json(self.out / "r1" / "batch_002" / "annotations" / "instances_default.json")
        self.assertEqual((len(empty["images"]), empty["annotations"]), (2, []))

    def test_native_proposals_of_s05a_arrive_as_boxes_without_provenance(self):
        """Native ONP boxes preloaded by s05a are ordinary proposals in the CVAT batches."""
        coco_path = self.proposals / "proposals_coco.json"
        document = read_json(coco_path)
        fid = frame_id("B", 1)
        image = next(i for i in document["images"] if i["frame_id"] == fid)
        document["annotations"].append({
            "id": 99, "image_id": image["id"], "category_id": CATEGORY_IDS["billete"],
            "bbox": [3, 4, 20, 10], "area": 200, "iscrowd": 0, "score": 1.0,
            "detector": "native"})
        write_json(coco_path, document)
        self.assertEqual(self.export()[0], 0)
        doc = read_json(self.out / "r1" / "batch_001" / "annotations" / "instances_default.json")
        names = {img["id"]: img["file_name"] for img in doc["images"]}
        billete = [a for a in doc["annotations"] if a["category_id"] == CATEGORY_IDS["billete"]]
        self.assertEqual([(names[a["image_id"]], a["bbox"], a["segmentation"]) for a in billete],
                         [(f"{fid}.jpg", [3, 4, 20, 10], [])])
        self.assertTrue(all("score" not in a and "detector" not in a
                            for a in doc["annotations"]))
        _, batches = read_csv(self.out / "r1" / "batches.csv")
        self.assertEqual(sum(int(r["n_proposals"]) for r in batches), 4)

    def test_labels_batches_csv_and_meta(self):
        self.assertEqual(self.export()[0], 0)
        root = self.out / "r1"
        self.assertEqual(read_json(root / "labels.json"),
                         [{"name": o.key, "attributes": []} for o in ONP_OBJECTS])
        columns, rows = read_csv(root / "batches.csv")
        self.assertEqual(columns, ["batch_id", "frame_id", "video_id", "split", "n_proposals"])
        self.assertEqual([r["batch_id"] for r in rows], ["batch_001"] * 5 + ["batch_002"] * 2)
        self.assertEqual(rows[0], {"batch_id": "batch_001", "frame_id": frame_id("A", 0),
                                   "video_id": "A", "split": "train", "n_proposals": "0"})
        self.assertEqual(rows[3]["n_proposals"], "2")
        meta = read_json(root / "meta.json")
        self.assertEqual(meta["version"], "r1")
        self.assertEqual(meta["batch_size"], 5)
        self.assertEqual(meta["source"]["version"], "v1")
        self.assertTrue(meta["source"]["meta"].endswith("meta.json"))
        self.assertTrue(meta["created_at"].endswith("Z"))
        self.assertEqual((meta["counts"]["frames"], meta["counts"]["proposals"],
                          meta["counts"]["batches"]), (7, 3, 2))
        self.assertIn("Upload annotations", (root / "HOW_TO_REVIEW.md").read_text())

    def test_missing_frame_exits_2_without_outputs(self):
        (self.frames / "C" / f"{frame_id('C', 1)}.jpg").unlink()
        code, _, err = self.export()
        self.assertEqual(code, 2)
        self.assertIn(frame_id("C", 1), err)
        self.assertFalse(self.out.exists())

    def test_existing_version_needs_overwrite(self):
        self.assertEqual(self.export()[0], 0)
        code, _, err = self.export()
        self.assertEqual(code, 2)
        self.assertIn("already exists; pass --overwrite", err)
        code, _, err = self.export("--overwrite", "--batch-size", "10")
        self.assertEqual(code, 0, err)
        self.assertFalse((self.out / "r1" / "batch_002").exists())  # stale batch removed

    def test_output_inside_frames_dir_is_refused(self):
        code, _, err = run("export", "--proposals", str(self.proposals),
                           "--frames-dir", str(self.frames), "--output-dir", str(self.frames / "x"))
        self.assertEqual(code, 2)
        self.assertIn("inside the frames dir", err)
        self.assertFalse((self.frames / "x").exists())

    def test_bad_version_name(self):
        code, _, err = self.export("--version", "../r1")
        self.assertEqual(code, 2)
        self.assertIn("invalid version", err)

    def test_frame_missing_from_frames_csv_exits_2(self):
        (self.proposals / "frames.csv").write_text(
            "frame_id,video_id,split\n" f"{frame_id('A', 0)},A,train\n", encoding="utf-8")
        code, _, err = self.export()
        self.assertEqual(code, 2)
        self.assertIn("not in frames.csv", err)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
