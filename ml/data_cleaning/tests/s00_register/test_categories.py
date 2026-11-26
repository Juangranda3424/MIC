"""Domain tests: mapping of source class labels to the unified model categories."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_register.domain.categories import (
    LABELED_CATEGORIES,
    SOURCE_EXCLUDED_LABELS,
    UNIFIED_CATEGORIES,
    unify_category,
)


class UnifyCategoryTest(unittest.TestCase):
    def test_dataset_labels(self):
        expected = {
            "Handgun": "arma_de_fuego",
            "Knife": "cuchillo",
            "No_Gun": "sin_objeto",
        }
        for raw, unified in expected.items():
            self.assertEqual(unify_category(raw), unified, raw)

    def test_long_firearm_labels_are_excluded_not_mapped(self):
        self.assertEqual(SOURCE_EXCLUDED_LABELS, {"Machine_Gun": "long_firearm",
                                                  "Short_rifle": "long_firearm"})
        for raw in SOURCE_EXCLUDED_LABELS:
            self.assertEqual(unify_category(raw), "", raw)

    def test_own_recording_codes(self):
        expected = {
            "AF": "arma_de_fuego",
            "CU": "cuchillo",
            "ONP": "objeto_no_peligroso",
            "SO": "sin_objeto",
        }
        for raw, unified in expected.items():
            self.assertEqual(unify_category(raw), unified, raw)

    def test_unknown_returns_blank(self):
        for raw in ("", "Rifle", "HG", "NEG", "handgun", None):
            self.assertEqual(unify_category(raw), "", raw)

    def test_category_sets(self):
        self.assertEqual(
            UNIFIED_CATEGORIES,
            {"arma_de_fuego", "cuchillo", "objeto_no_peligroso", "sin_objeto"},
        )
        self.assertEqual(
            LABELED_CATEGORIES, {"arma_de_fuego", "cuchillo", "objeto_no_peligroso"}
        )


if __name__ == "__main__":
    unittest.main()
