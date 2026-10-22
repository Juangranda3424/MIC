"""Tests for the ordered detection classes shared by materialize and export."""

from __future__ import annotations

import unittest

from ml.data_cleaning.common.categories import (
    DETECTION_CLASSES, LABELED_CATEGORIES, SIN_OBJETO, detection_class_id,
)


class DetectionClassesTest(unittest.TestCase):
    def test_order_follows_proc01(self):
        self.assertEqual(DETECTION_CLASSES, ("arma_de_fuego", "cuchillo", "objeto_no_peligroso"))

    def test_same_set_as_labeled_categories(self):
        self.assertEqual(set(DETECTION_CLASSES), LABELED_CATEGORIES)

    def test_class_id(self):
        self.assertEqual([detection_class_id(n) for n in DETECTION_CLASSES], [0, 1, 2])

    def test_sin_objeto_and_unknown_have_no_id(self):
        for name in (SIN_OBJETO, "pistola", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                detection_class_id(name)


if __name__ == "__main__":
    unittest.main()
