"""Domain tests: video-level acceptance criteria and the row model."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_register.domain.criteria import evaluate_row
from ml.data_cleaning.s00_register.domain.video_record import COLUMNS


def base_row(**overrides) -> dict:
    row = {
        "category": "sin_objeto", "camera_id": "C1", "location_id": "P1", "subject_id": "V1",
        "license_or_consent": "CC BY-NC 3.0",
        "has_label_json": "false", "duplicate_of": "", "fps": 30.0, "width": 640,
        "height": 480, "duration_s": 2.5, "codec": "h264",
    }
    row.update(overrides)
    return row


class ColumnsTest(unittest.TestCase):
    def test_new_columns_appended_in_order(self):
        self.assertEqual(
            COLUMNS[-7:],
            ["fps", "width", "height", "duration_s", "codec", "status", "exclusion_reason"],
        )
        self.assertEqual(COLUMNS[:13][-1], "duplicate_of")

    def test_license_after_source(self):
        idx = COLUMNS.index("source")
        self.assertEqual(COLUMNS[idx + 1], "license_or_consent")

    def test_source_category_after_category(self):
        idx = COLUMNS.index("category")
        self.assertEqual(COLUMNS[idx + 1], "source_category")


class EvaluateRowTest(unittest.TestCase):
    def assertExcluded(self, row, code):
        self.assertEqual(evaluate_row(row), ("excluded", code))

    def test_unreadable(self):
        self.assertExcluded(base_row(fps="", width="", height="", duration_s="", codec=""), "unreadable")
        self.assertExcluded(base_row(width=None), "unreadable")

    def test_duplicate(self):
        self.assertExcluded(base_row(duplicate_of="other"), "duplicate")

    def test_unknown_category(self):
        for cat in ("Rifle", "", "Handgun", "No_Gun", "HG", "NEG"):
            self.assertExcluded(base_row(category=cat), "unknown_category")

    def test_missing_metadata(self):
        for key in ("camera_id", "location_id", "subject_id"):
            self.assertExcluded(base_row(**{key: ""}), "missing_metadata")

    def test_low_resolution(self):
        self.assertExcluded(base_row(width=639), "low_resolution")
        self.assertExcluded(base_row(height=479), "low_resolution")

    def test_low_fps(self):
        self.assertExcluded(base_row(fps=14.9), "low_fps")
        self.assertExcluded(base_row(fps=None), "low_fps")
        self.assertExcluded(base_row(fps=""), "low_fps")

    def test_missing_license(self):
        self.assertExcluded(base_row(license_or_consent=""), "missing_license")
        self.assertExcluded(base_row(license_or_consent=None), "missing_license")

    def test_missing_license_is_last_rule(self):
        self.assertExcluded(base_row(license_or_consent="", fps=1), "low_fps")
        self.assertExcluded(base_row(license_or_consent="", duplicate_of="x"), "duplicate")

    def test_first_failing_rule_wins(self):
        self.assertExcluded(base_row(duplicate_of="x", category="Rifle", width=10), "duplicate")
        self.assertExcluded(base_row(category="Rifle", camera_id=""), "unknown_category")

    def test_pending_label_for_labeled_categories_without_label(self):
        for cat in ("arma_de_fuego", "cuchillo", "objeto_no_peligroso"):
            self.assertEqual(evaluate_row(base_row(category=cat)), ("pending_label", ""))

    def test_accepted(self):
        self.assertEqual(evaluate_row(base_row()), ("accepted", ""))
        for cat in ("arma_de_fuego", "cuchillo", "objeto_no_peligroso"):
            self.assertEqual(
                evaluate_row(base_row(category=cat, has_label_json="true")), ("accepted", "")
            )

    def test_sin_objeto_accepted_without_label(self):
        self.assertEqual(
            evaluate_row(base_row(category="sin_objeto", has_label_json="false")), ("accepted", "")
        )

    def test_numeric_strings_from_csv(self):
        self.assertEqual(
            evaluate_row(base_row(fps="29.97", width="1280", height="720")), ("accepted", "")
        )


if __name__ == "__main__":
    unittest.main()
