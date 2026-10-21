"""Domain tests: class mapping by name and box placement (scaling, clipping, zero-area drop)."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s05_import_labels.domain.errors import ImportLabelsError
from ml.data_cleaning.s05_import_labels.domain.geometry import PlacedBox, place_box
from ml.data_cleaning.s05_import_labels.domain.labels import LabelBox, resolve_class

MAP = {"Handgun": "arma_de_fuego", "Machine_Gun": "arma_de_fuego", "No_Gun": "sin_objeto"}


def box(x, y, w, h) -> LabelBox:
    return LabelBox(annotation_id="7", class_name="Handgun", x=x, y=y, width=w, height=h)


class ResolveClassTest(unittest.TestCase):
    def test_by_name(self):
        self.assertEqual(resolve_class("Machine_Gun", MAP, case_sensitive=True), "arma_de_fuego")
        self.assertEqual(resolve_class("No_Gun", MAP, case_sensitive=True), "sin_objeto")

    def test_unknown_is_blank(self):
        self.assertEqual(resolve_class("Rifle", MAP, case_sensitive=True), "")

    def test_case_sensitivity(self):
        self.assertEqual(resolve_class("handgun", MAP, case_sensitive=True), "")
        self.assertEqual(resolve_class("handgun", MAP, case_sensitive=False), "arma_de_fuego")


class PlaceBoxTest(unittest.TestCase):
    def test_native_keeps_coordinates(self):
        placed = place_box(box(10, 20, 30, 40), (999, 999), (640, 480), "native")
        self.assertEqual(placed, PlacedBox(10, 20, 30, 40, clipped=False))

    def test_declared_same_size_is_identity(self):
        placed = place_box(box(1811, 518, 90, 70), (1920, 1080), (1920, 1080),
                           "declared_image_size")
        self.assertEqual(placed, PlacedBox(1811, 518, 90, 70, clipped=False))

    def test_declared_scales_to_frame(self):
        placed = place_box(box(64, 48, 32, 24), (640, 480), (1920, 1080), "declared_image_size")
        self.assertEqual(placed, PlacedBox(192, 108, 96, 54, clipped=False))

    def test_declared_size_must_be_positive(self):
        for declared in ((0, 480), (640, 0), None):
            with self.subTest(declared=declared), self.assertRaises(ImportLabelsError):
                place_box(box(1, 1, 2, 2), declared, (640, 480), "declared_image_size")

    def test_unknown_space_rejected(self):
        with self.assertRaises(ImportLabelsError):
            place_box(box(1, 1, 2, 2), (640, 480), (640, 480), "normalized")

    def test_clip_to_bounds(self):
        placed = place_box(box(-5, 470, 20, 20), (640, 480), (640, 480), "native")
        self.assertEqual(placed, PlacedBox(0, 470, 15, 10, clipped=True))
        placed = place_box(box(630, -2, 20, 10), (640, 480), (640, 480), "native")
        self.assertEqual(placed, PlacedBox(630, 0, 10, 8, clipped=True))

    def test_fractional_inside_not_clipped(self):
        placed = place_box(box(638.5, 0.25, 1.5, 3.75), (640, 480), (640, 480), "native")
        self.assertEqual(placed, PlacedBox(638.5, 0.25, 1.5, 3.75, clipped=False))

    def test_zero_area_dropped(self):
        cases = [box(10, 10, 0, 5), box(700, 10, 20, 20), box(10, 10, 0.5, 1.5),
                 box(-30, 10, 20, 20)]
        for case in cases:
            with self.subTest(case=case):
                self.assertIsNone(place_box(case, (640, 480), (640, 480), "native"))

    def test_area_of_one_pixel_kept(self):
        self.assertIsNotNone(place_box(box(10, 10, 1, 1), (640, 480), (640, 480), "native"))


if __name__ == "__main__":
    unittest.main()
