"""Tests for the pure detection → proposal rule (remap, confidence, clipping)."""

from __future__ import annotations

import math
import unittest

from ml.data_cleaning.s05a_preannotate.domain.errors import PreannotateError
from ml.data_cleaning.s05a_preannotate.domain.proposals import Detection, to_proposal


class ToProposalTest(unittest.TestCase):
    def test_coco_detection_is_remapped_to_its_object(self):
        p = to_proposal("coco", Detection("cell phone", 0.8, 10, 20, 40, 80), 640, 480, 0.25)
        self.assertEqual((p.object_key, p.class_name, p.detector, p.query),
                         ("celular", "objeto_no_peligroso", "coco", "cell phone"))
        self.assertEqual((p.x, p.y, p.width, p.height, p.confidence), (10, 20, 30, 60, 0.8))

    def test_yoloe_detection_is_remapped_by_prompt(self):
        p = to_proposal("yoloe", Detection("broom", 0.5, 0, 0, 5, 100), 640, 480, 0.25)
        self.assertEqual(p.object_key, "escoba")

    def test_below_confidence_is_dropped(self):
        self.assertIsNone(to_proposal("coco", Detection("bottle", 0.2, 0, 0, 9, 9), 640, 480, 0.25))
        self.assertIsNotNone(to_proposal("coco", Detection("bottle", 0.25, 0, 0, 9, 9), 640, 480, 0.25))

    def test_box_is_clipped_to_the_frame(self):
        p = to_proposal("coco", Detection("umbrella", 0.9, -5, -3, 650, 490), 640, 480, 0.25)
        self.assertEqual((p.x, p.y, p.width, p.height), (0, 0, 640, 480))

    def test_box_under_one_square_pixel_after_clipping_is_dropped(self):
        self.assertIsNone(to_proposal("coco", Detection("bottle", 0.9, 639.5, 10, 700, 11.5),
                                      640, 480, 0.25))
        self.assertIsNone(to_proposal("coco", Detection("bottle", 0.9, 700, 10, 800, 50),
                                      640, 480, 0.25))

    def test_query_outside_the_detector_list_is_an_error(self):
        for detector, query in (("coco", "person"), ("yoloe", "cell phone")):
            with self.subTest(detector=detector, query=query), self.assertRaises(PreannotateError):
                to_proposal(detector, Detection(query, 0.9, 0, 0, 9, 9), 640, 480, 0.25)

    def test_non_finite_values_are_an_error(self):
        for det in (Detection("bottle", math.nan, 0, 0, 9, 9),
                    Detection("bottle", 0.9, 0, math.inf, 9, 9)):
            with self.subTest(det=det), self.assertRaises(PreannotateError):
                to_proposal("coco", det, 640, 480, 0.25)


if __name__ == "__main__":
    unittest.main()
