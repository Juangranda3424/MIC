"""Quality tests: excluded frames are counted by reason and measured nowhere."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.common.csv_io import read_table
from ml.data_cleaning.s07_quality.adapters.html_report import render_report
from ml.data_cleaning.s07_quality.application.build_quality import (
    QualityInputs, build_quality, summary_lines,
)
from ml.data_cleaning.s07_quality.cli import main
from ml.data_cleaning.s07_quality.domain.config import QualityConfig

from .helpers import Dataset, write_csv

EXCLUDED_IDS = ("G_train_f00000", "G_train_f00001")


class ExcludedFramesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Dataset(Path(self._tmp.name))
        for row in self.data.label_frame_rows:
            if row["frame_id"] in EXCLUDED_IDS:
                row.update(label_state="excluded", box_count="0",
                           exclusion_reason="long_firearm")
        self.boxes = [b for b in self.data.box_rows if b["frame_id"] not in EXCLUDED_IDS]
        self.data.write_labels(self.data.label_frame_rows, self.boxes)

    def build(self):
        d = self.data
        return build_quality(QualityInputs(
            index_rows=read_table(d.index)[1], manifest_rows=read_table(d.manifest)[1],
            assignment_rows=read_table(d.assignment)[1],
            label_frame_rows=read_table(d.labels_dir / "frames.csv")[1],
            box_rows=read_table(d.labels_dir / "boxes.csv")[1], label_meta={"version": "v1"},
            redundancy_rows=read_table(d.redundancy)[1], extract_flags=None,
            frames_dir=d.frames_dir), QualityConfig.from_dict({}))

    def test_excluded_frames_are_not_measured_and_never_background(self):
        result = self.build()
        counts = result.metrics["counts"]
        self.assertEqual((counts["frames"], counts["videos"], counts["boxes"],
                          counts["selected_frames"]), (10, 5, 4, 10))
        self.assertNotIn("excluded", counts["label_states"])
        self.assertEqual(counts["excluded"], {"frames": 2, "videos": 1,
                                              "by_reason": {"long_firearm": 2}})
        train = result.metrics["background_share"]["train"]
        self.assertEqual((train["background"], train["frames"]), (2, 2))
        self.assertEqual(result.metrics["integrity"]["total_errors"], 0)

    def test_summary_and_report_show_the_excluded_count(self):
        result = self.build()
        self.assertIn("excluded frames: 2 in 1 videos (long_firearm 2), not measured",
                      summary_lines(result))
        self.assertIn("Excluded frames: long_firearm", render_report(result.metrics))

    def test_box_left_on_an_excluded_frame_is_an_integrity_error(self):
        self.data.write_labels(self.data.label_frame_rows, self.data.box_rows)
        integrity = self.build().metrics["integrity"]
        self.assertGreater(integrity["total_errors"], 0)

    def test_labels_written_before_exclusion_are_rejected(self):
        columns = ["frame_id", "label_state", "box_count"]
        write_csv(self.data.labels_dir / "frames.csv", columns,
                  [{k: r[k] for k in columns} for r in self.data.label_frame_rows])
        d, err = self.data, StringIO()
        argv = ["--manifest", str(d.manifest), "--assignment", str(d.assignment),
                "--index", str(d.index), "--frames-dir", str(d.frames_dir),
                "--labels-dir", str(d.labels_dir),
                "--output-dir", str(d.base / "reports")]
        with redirect_stdout(StringIO()), redirect_stderr(err):
            code = main(argv)
        self.assertEqual(code, 2)
        self.assertIn("exclusion_reason", err.getvalue())


if __name__ == "__main__":
    unittest.main()
