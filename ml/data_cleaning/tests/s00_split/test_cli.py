"""CLI tests: file I/O, freeze/unfreeze on disk and exit codes."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s00_split.cli import main
from ml.data_cleaning.s00_split.domain.assignment import OUTPUT_COLUMNS

from .helpers import GROUPS, balanced_rows, row

MANIFEST_COLUMNS = [
    "video_id", "category", "sha256", "camera_id", "location_id", "subject_id", "status",
]


class MainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.manifest = base / "manifest.csv"
        self.config = base / "groups.json"
        self.output = base / "out" / "split_assignment.csv"
        self.write_manifest(balanced_rows())
        self.write_config({"group_key": "location_id", "groups": GROUPS, "frozen_test": None})

    def write_manifest(self, rows, columns=MANIFEST_COLUMNS):
        with self.manifest.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def write_config(self, data):
        self.config.write_text(json.dumps(data))

    def read_config(self):
        return json.loads(self.config.read_text())

    def run_main(self, *extra) -> int:
        argv = ["--manifest", str(self.manifest), "--config", str(self.config),
                "--output", str(self.output), *extra]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return main(argv)

    def test_writes_assignment_without_fps_column(self):
        self.assertEqual(self.run_main(), 0)
        with self.output.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 8)
        self.assertEqual(list(rows[0].keys()), OUTPUT_COLUMNS)

    def test_check_failure_exits_one_without_output(self):
        self.write_manifest(balanced_rows() + [row("P7_new", "P7")])
        self.assertEqual(self.run_main(), 1)
        self.assertFalse(self.output.exists())

    def test_config_with_group_in_two_splits_exits_one(self):
        self.write_config({"group_key": "location_id",
                           "groups": {**GROUPS, "val": ["P4", "P1"]}})
        self.assertEqual(self.run_main(), 1)

    def test_missing_files_or_columns_exit_two(self):
        self.config.unlink()
        self.assertEqual(self.run_main(), 2)
        self.write_config({"group_key": "location_id", "groups": GROUPS})
        self.write_manifest(balanced_rows(), columns=["video_id", "status"])
        self.assertEqual(self.run_main(), 2)
        self.config.write_text("{not json")
        self.assertEqual(self.run_main(), 2)

    def test_freeze_writes_config_and_guards_later_runs(self):
        self.assertEqual(self.run_main("--freeze"), 0)
        frozen = self.read_config()["frozen_test"]["videos"]
        self.assertEqual(frozen, [{"video_id": "P2_gun", "sha256": "h-P2_gun"},
                                  {"video_id": "P2_neg", "sha256": "h-P2_neg"}])
        self.assertEqual(self.read_config()["groups"], GROUPS)
        self.assertEqual(self.run_main(), 0)
        self.write_manifest(balanced_rows() + [row("P2_new", "P2")])
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(self.run_main("--unfreeze"), 0)
        self.assertIsNone(self.read_config()["frozen_test"])

    def test_train_only_config_runs_only_when_coverage_is_not_required(self):
        groups = {"train": ["P1", "P2", "P3", "P4"], "val": [], "test": []}
        self.write_config({"group_key": "location_id", "groups": groups})
        self.assertEqual(self.run_main(), 1)
        self.assertFalse(self.output.exists())
        self.write_config({"group_key": "location_id", "groups": groups,
                           "require_category_coverage": False})
        self.assertEqual(self.run_main(), 0)
        with self.output.open(newline="") as fh:
            self.assertEqual({r["split"] for r in csv.DictReader(fh)}, {"train"})

    def test_freeze_keeps_the_coverage_opt_out_in_the_config(self):
        groups = {"train": ["P1", "P2", "P3", "P4"], "val": [], "test": []}
        self.write_config({"group_key": "location_id", "groups": groups,
                           "require_category_coverage": False})
        self.assertEqual(self.run_main("--freeze"), 0)
        self.assertIs(self.read_config()["require_category_coverage"], False)

    def test_freeze_and_unfreeze_are_exclusive(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.run_main("--freeze", "--unfreeze")


if __name__ == "__main__":
    unittest.main()
