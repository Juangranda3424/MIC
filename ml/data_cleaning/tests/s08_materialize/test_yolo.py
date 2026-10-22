"""Tests for YOLO label lines (normalized centre format, 6 decimals)."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s08_materialize.domain.errors import MaterializeError
from ml.data_cleaning.s08_materialize.domain.selection import Box
from ml.data_cleaning.s08_materialize.domain.yolo import label_text, yolo_line


class YoloLineTest(unittest.TestCase):
    def test_normalized_centre_format(self):
        line = yolo_line(0, Box("arma_de_fuego", 142.0, 127.5, 18.0, 20.0), 640, 480)
        self.assertEqual(line, "0 0.235937 0.286458 0.028125 0.041667")

    def test_full_frame_box_is_one(self):
        self.assertEqual(yolo_line(2, Box("objeto_no_peligroso", 0, 0, 64, 48), 64, 48),
                         "2 0.500000 0.500000 1.000000 1.000000")

    def test_out_of_frame_or_bad_size_raises(self):
        with self.assertRaises(MaterializeError):
            yolo_line(0, Box("arma_de_fuego", 50, 0, 20, 10), 64, 48)
        with self.assertRaises(MaterializeError):
            yolo_line(0, Box("arma_de_fuego", 0, 0, 0, 10), 64, 48)
        with self.assertRaises(MaterializeError):
            yolo_line(0, Box("arma_de_fuego", 0, 0, 10, 10), 0, 48)


class LabelTextTest(unittest.TestCase):
    def test_empty_for_no_boxes(self):
        self.assertEqual(label_text((), 64, 48), "")

    def test_one_line_per_box_with_class_ids(self):
        boxes = (Box("cuchillo", 0, 0, 32, 24), Box("arma_de_fuego", 32, 24, 32, 24))
        self.assertEqual(label_text(boxes, 64, 48),
                         "1 0.250000 0.250000 0.500000 0.500000\n"
                         "0 0.750000 0.750000 0.500000 0.500000\n")

    def test_unknown_class_raises(self):
        with self.assertRaises(MaterializeError):
            label_text((Box("sin_objeto", 0, 0, 10, 10),), 64, 48)


if __name__ == "__main__":
    unittest.main()
