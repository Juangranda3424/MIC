"""Application tests: the assign_splits use case, freeze/unfreeze and the summary."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_split.application.assign_splits import (
    assign_splits, freeze_test, summary_lines, unfreeze_test,
)
from ml.data_cleaning.s00_split.domain.errors import SplitError

from .helpers import balanced_rows, config, row


class AssignSplitsTest(unittest.TestCase):
    def test_runs_every_check(self):
        result = assign_splits(balanced_rows(), config())
        self.assertEqual(len(result.rows), 8)
        self.assertTrue(any("subject V1" in w for w in result.warnings))
        rows = [r for r in balanced_rows() if r["video_id"] != "P2_gun"]
        with self.assertRaisesRegex(SplitError, "arma_de_fuego.*test"):
            assign_splits(rows, config())

    def test_freeze_then_changed_test_fails_until_unfrozen(self):
        cfg = freeze_test(config(), assign_splits(balanced_rows(), config()))
        self.assertEqual([v.video_id for v in cfg.frozen_test], ["P2_gun", "P2_neg"])
        assign_splits(balanced_rows(), cfg)
        grown = balanced_rows() + [row("P2_new", "P2")]
        with self.assertRaisesRegex(SplitError, "--unfreeze"):
            assign_splits(grown, cfg)
        self.assertIsNone(unfreeze_test(cfg).frozen_test)
        assign_splits(grown, unfreeze_test(cfg))

    def test_freeze_keeps_groups(self):
        cfg = freeze_test(config(), assign_splits(balanced_rows(), config()))
        self.assertEqual(cfg.groups, config().groups)

    def test_summary(self):
        rows = balanced_rows() + [row("P1_bad", "P1", status="excluded")]
        lines = summary_lines(assign_splits(rows, config()))
        self.assertIn("assigned: 8", lines)
        self.assertIn("skipped (not assignable): {'excluded': 1}", lines)
        self.assertIn("train: 4 (50.0%)", lines)
        self.assertIn("test by category: {'arma_de_fuego': 1, 'sin_objeto': 1}", lines)


if __name__ == "__main__":
    unittest.main()
