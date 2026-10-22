"""Adapter tests: the COCO label reader (absent file, parsing by category name, bad files)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s05_import_labels.adapters.coco_reader import read_coco

from .helpers import coco


class CocoReaderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "label.json"

    def write(self, data) -> None:
        self.path.write_text(json.dumps(data))

    def test_absent_file_is_none(self):
        self.assertIsNone(read_coco(self.path))

    def test_parses_images_and_boxes_by_name(self):
        self.write(coco({1: (640, 480), 2: (640, 480)}, [(2, [1.5, 2, 30, 40])],
                        name="Machine_Gun"))
        doc = read_coco(self.path)
        self.assertEqual(sorted(doc.images), [1, 2])
        self.assertEqual(doc.images[1].boxes, [])
        (only,) = doc.images[2].boxes
        self.assertEqual((only.class_name, only.x, only.y, only.width, only.height,
                          only.annotation_id), ("Machine_Gun", 1.5, 2, 30, 40, "1"))
        self.assertEqual((doc.images[2].width, doc.images[2].height), (640, 480))

    def test_category_ids_are_per_file(self):
        data = coco({1: (640, 480)}, [(1, [0, 0, 5, 5])])
        data["categories"] = [{"id": 1, "name": "Knife"}, {"id": 2, "name": "Handgun"}]
        data["annotations"][0]["category_id"] = 2
        self.write(data)
        self.assertEqual(read_coco(self.path).images[1].boxes[0].class_name, "Handgun")

    def test_malformed_files_raise_value_error(self):
        broken = [
            "not json",
            json.dumps([]),
            json.dumps({"images": [], "annotations": []}),
            json.dumps(coco({1: (640, 480)}, [(2, [0, 0, 5, 5])])),            # unknown image
            json.dumps(coco({1: (640, 480)}, [(1, [0, 0, 5])])),               # short bbox
            json.dumps(coco({1: (640, 480)}, [(1, [0, 0, -5, 5])])),           # negative size
            json.dumps(coco({1: (640, 480)}, [(1, [0, 0, True, 5])])),         # bool as number
        ]
        unknown_category = coco({1: (640, 480)}, [(1, [0, 0, 5, 5])])
        unknown_category["annotations"][0]["category_id"] = 9
        broken.append(json.dumps(unknown_category))
        for text in broken:
            self.path.write_text(text)
            with self.subTest(text=text[:60]), self.assertRaises(ValueError) as ctx:
                read_coco(self.path)
            self.assertIn("label.json", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
