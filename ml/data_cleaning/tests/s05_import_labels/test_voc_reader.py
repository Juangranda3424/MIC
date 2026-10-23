"""Adapter tests: the VOC reader (one xml per image) and the per-folder xml locator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s05_import_labels.adapters.voc_reader import find_voc_files, read_voc

from .helpers import voc_xml

FRAME_REGEX = r"^(?P<segment>.+)_frame_(?P<frame>\d+)$"


class VocReaderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "Cam1-X_Segment_0_x264_frame_11.xml"

    def test_absent_file_is_none(self):
        self.assertIsNone(read_voc(self.path))

    def test_parses_size_and_boxes_by_name(self):
        self.path.write_text(voc_xml((1920, 1080), [("Knife", (864.79, 497.03, 905.78, 534.05)),
                                                    ("Handgun", (1084, 461, 1114, 510))]))
        doc = read_voc(self.path)
        (image,) = doc.images.values()
        self.assertEqual((image.width, image.height), (1920, 1080))
        knife, gun = image.boxes
        self.assertEqual((knife.annotation_id, knife.class_name), ("0", "Knife"))
        self.assertAlmostEqual(knife.x, 864.79)
        self.assertAlmostEqual(knife.y, 497.03)
        self.assertAlmostEqual(knife.width, 905.78 - 864.79)
        self.assertAlmostEqual(knife.height, 534.05 - 497.03)
        self.assertEqual((gun.annotation_id, gun.class_name, gun.x, gun.width),
                         ("1", "Handgun", 1084.0, 30.0))

    def test_no_objects_is_an_image_without_boxes(self):
        self.path.write_text(voc_xml((1920, 1080), []))
        (image,) = read_voc(self.path).images.values()
        self.assertEqual(image.boxes, [])

    def test_malformed_files_raise_value_error_naming_the_file(self):
        broken = [
            "not xml",
            "<other/>",
            "<annotation><object><name>Knife</name></object></annotation>",  # no size
            voc_xml((1920, 1080), [("Knife", (10, 10, 5, 20))]),           # xmax < xmin
            voc_xml((1920, 1080), [("Knife", (10, 10, 20, 5))]),           # ymax < ymin
            voc_xml((1920, 1080), [("Knife", (10, 10, 20, 20))]).replace("<xmin>10", "<xmin>a"),
            voc_xml((1920, 1080), [("Knife", (10, 10, 20, 20))]).replace("<ymax>20</ymax>", ""),
            voc_xml((1920, 1080), [("Knife", (10, 10, 20, 20))]).replace("<name>Knife</name>", ""),
            voc_xml((1920, 1080), [("Knife", (10, 10, 20, 20))]).replace("<xmin>10", "<xmin>nan"),
            voc_xml((0, 1080), []),
            '<?xml version="1.0"?><!DOCTYPE a [<!ENTITY x "y">]><annotation/>',
        ]
        for text in broken:
            with self.subTest(text=text[:60]):
                self.path.write_text(text)
                with self.assertRaises(ValueError) as ctx:
                    read_voc(self.path)
                self.assertIn(self.path.name, str(ctx.exception))


class FindVocFilesTest(unittest.TestCase):
    def test_maps_segment_and_frame_number_to_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("SegA_frame_1.xml", "SegA_frame_012.xml", "SegB_frame_1.xml",
                         "SegA_frame_1.jpg", "stray.xml", "SegA_frame_2.XML"):
                (folder / name).write_text("x")
            found = find_voc_files(folder, FRAME_REGEX)
        self.assertEqual(found, {("SegA", 1): folder / "SegA_frame_1.xml",
                                 ("SegA", 12): folder / "SegA_frame_012.xml",
                                 ("SegA", 2): folder / "SegA_frame_2.XML",
                                 ("SegB", 1): folder / "SegB_frame_1.xml"})

    def test_missing_folder_is_empty(self):
        self.assertEqual(find_voc_files(Path("/nonexistent/folder"), FRAME_REGEX), {})


if __name__ == "__main__":
    unittest.main()
