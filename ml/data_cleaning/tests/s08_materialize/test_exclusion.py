"""Materialize tests: excluded frames never reach the dataset, not even as background."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s08_materialize.cli import main

from .helpers import Dataset, write_csv

EXCLUDED_IDS = ("G_train_f00000", "N_val_f00000")


class ExcludedFramesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Dataset(Path(self._tmp.name))
        self.out = Path(self._tmp.name) / "processed" / "ds"
        for row in self.data.label_rows:
            if row["frame_id"] in EXCLUDED_IDS:
                row.update(label_state="excluded", box_count="0",
                           exclusion_reason="long_firearm")
        self.data.box_rows = [b for b in self.data.box_rows
                              if b["frame_id"] not in EXCLUDED_IDS]
        self.data.write()

    def run_cli(self, redundancy: bool = True) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(self.data.argv(self.out, redundancy=redundancy))
        return code, out.getvalue(), err.getvalue()

    def test_excluded_frames_are_not_written_and_are_reported_by_reason(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        written = {p.stem for p in (self.out / "images").rglob("*.jpg")}
        written |= {p.stem for p in (self.out / "labels").rglob("*.txt")}
        self.assertEqual(len(written), 10)
        self.assertFalse(written & set(EXCLUDED_IDS))
        index = (self.out / "materialized_index.csv").read_text(encoding="utf-8")
        self.assertFalse([i for i in EXCLUDED_IDS if i in index])
        report = json.loads((self.out / "leakage_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["selection"]["excluded"], {"long_firearm": 2})
        self.assertEqual(report["selection"]["selected"], 10)
        self.assertIn("excluded: 2 frames (long_firearm 2)", out)

    def test_excluded_without_redundancy(self):
        code, out, err = self.run_cli(redundancy=False)
        self.assertEqual(code, 0, err)
        self.assertIn("excluded: 2 frames (long_firearm 2)", out)

    def test_labels_written_before_exclusion_are_rejected(self):
        columns = ["frame_id", "label_state", "box_count"]
        write_csv(self.data.labels_dir / "frames.csv", columns,
                  [{k: r[k] for k in columns} for r in self.data.label_rows])
        code, _, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("exclusion_reason", err)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
