"""Domain tests: group assignment and the pure leakage/coverage/freeze checks."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_split.domain.assignment import (
    OUTPUT_COLUMNS, assign_rows, check_category_coverage, check_frozen_test,
    check_hash_leakage, leakage_warnings, snapshot_test_set,
)
from ml.data_cleaning.s00_split.domain.config import FrozenVideo
from ml.data_cleaning.s00_split.domain.errors import SplitError

from .helpers import balanced_rows, config, row


class AssignRowsTest(unittest.TestCase):
    def test_each_row_gets_its_group_split(self):
        assigned, skipped = assign_rows(balanced_rows(), config())
        self.assertEqual(skipped, {})
        got = {r["video_id"]: r["split"] for r in assigned}
        self.assertEqual(got["P1_gun"], "train")
        self.assertEqual(got["P3_neg"], "train")
        self.assertEqual(got["P4_gun"], "val")
        self.assertEqual(got["P2_neg"], "test")

    def test_output_columns(self):
        assigned, _ = assign_rows(balanced_rows(), config())
        self.assertEqual(
            OUTPUT_COLUMNS,
            ["video_id", "sha256", "category", "location_id", "subject_id", "camera_id", "split"],
        )
        self.assertEqual(list(assigned[0].keys()), OUTPUT_COLUMNS)

    def test_excluded_rows_skipped_and_counted(self):
        rows = balanced_rows() + [
            row("P9_bad", "P9", status="excluded"), row("P1_dup", "P1", status="excluded"),
        ]
        assigned, skipped = assign_rows(rows, config())
        self.assertEqual(len(assigned), 8)
        self.assertEqual(skipped, {"excluded": 2})

    def test_pending_label_is_assigned(self):
        rows = balanced_rows() + [row("P1_pending", "P1", status="pending_label")]
        assigned, _ = assign_rows(rows, config())
        self.assertIn("P1_pending", {r["video_id"] for r in assigned})

    def test_unassigned_group_fails(self):
        rows = balanced_rows() + [row("P7_new", "P7"), row("blank", "")]
        with self.assertRaisesRegex(SplitError, r"unassigned group.*\(blank\).*P7"):
            assign_rows(rows, config())

    def test_output_sorted_by_split_then_video_id(self):
        assigned, _ = assign_rows(list(reversed(balanced_rows())), config())
        self.assertEqual([r["split"] for r in assigned][:4], ["train"] * 4)
        self.assertEqual(assigned[0]["video_id"], "P1_gun")
        self.assertEqual(assigned[-1]["split"], "test")


class CategoryCoverageTest(unittest.TestCase):
    def test_passes_when_every_split_has_every_category(self):
        check_category_coverage(assign_rows(balanced_rows(), config())[0])

    def test_fails_when_a_category_is_missing_from_a_split(self):
        rows = [r for r in balanced_rows() if r["video_id"] != "P4_neg"]
        with self.assertRaisesRegex(SplitError, "sin_objeto.*val"):
            check_category_coverage(assign_rows(rows, config())[0])

    def test_unknown_categories_are_ignored(self):
        rows = balanced_rows() + [row("P1_x", "P1", "other")]
        check_category_coverage(assign_rows(rows, config())[0])


class HashLeakageTest(unittest.TestCase):
    def test_passes_with_unique_hashes(self):
        check_hash_leakage(assign_rows(balanced_rows(), config())[0])

    def test_same_hash_in_two_splits_fails(self):
        rows = balanced_rows() + [row("P2_copy", "P2", sha256="h-P1_gun")]
        with self.assertRaisesRegex(SplitError, "h-P1_gun.*test.*train"):
            check_hash_leakage(assign_rows(rows, config())[0])

    def test_same_hash_within_one_split_is_not_leakage(self):
        rows = balanced_rows() + [row("P3_copy", "P3", sha256="h-P1_gun")]
        check_hash_leakage(assign_rows(rows, config())[0])


class FrozenTestCheckTest(unittest.TestCase):
    def setUp(self):
        self.assigned, _ = assign_rows(balanced_rows(), config())
        self.snapshot = snapshot_test_set(self.assigned)

    def test_snapshot_holds_test_videos_sorted(self):
        self.assertEqual(
            self.snapshot, (FrozenVideo("P2_gun", "h-P2_gun"), FrozenVideo("P2_neg", "h-P2_neg"))
        )

    def test_not_frozen_passes(self):
        check_frozen_test(self.assigned, config())

    def test_matching_freeze_passes(self):
        frozen = [{"video_id": v.video_id, "sha256": v.sha256} for v in self.snapshot]
        check_frozen_test(self.assigned, config(frozen=frozen))

    def test_changed_membership_fails(self):
        frozen = [{"video_id": "P2_gun", "sha256": "h-P2_gun"}]
        with self.assertRaisesRegex(SplitError, "frozen.*--unfreeze"):
            check_frozen_test(self.assigned, config(frozen=frozen))

    def test_changed_hash_fails(self):
        frozen = [
            {"video_id": "P2_gun", "sha256": "h-P2_gun"},
            {"video_id": "P2_neg", "sha256": "edited"},
        ]
        with self.assertRaisesRegex(SplitError, "--unfreeze"):
            check_frozen_test(self.assigned, config(frozen=frozen))


class WarningsTest(unittest.TestCase):
    def test_shared_subject_and_missing_camera(self):
        rows = balanced_rows() + [row("P1_c2", "P1", camera_id="C2")]
        warnings = leakage_warnings(assign_rows(rows, config())[0])
        self.assertTrue(any("subject V1" in w and "test, train, val" in w for w in warnings))
        self.assertTrue(any("camera C2" in w and "test, val" in w for w in warnings))

    def test_no_warnings_when_separated(self):
        rows = [
            row(r["video_id"], r["location_id"], r["category"], subject_id=r["location_id"])
            for r in balanced_rows()
        ]
        self.assertEqual(leakage_warnings(assign_rows(rows, config())[0]), [])


if __name__ == "__main__":
    unittest.main()
