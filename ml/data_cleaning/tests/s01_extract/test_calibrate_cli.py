"""Calibration CLI tests: sample/fit file I/O, overwrite guard, config write and exit codes."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s01_extract.application.calibrate import SAMPLE_COLUMNS
from ml.data_cleaning.s01_extract.application.extract_frames import INDEX_COLUMNS
from ml.data_cleaning.s01_extract.calibrate.cli import main

from .test_calibration import index_row, judged


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


class CalibrateCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.index = self.base / "frames_index.csv"
        self.out_dir = self.base / "calibration"
        self.sample_csv = self.out_dir / "calibration_sample.csv"
        self.config = self.base / "extract_config.json"
        self.config_data = {
            "fps": 3.0, "jpeg_quality": 4, "saturation_value": 240,
            "discard": {"black_max_luma": 5.0, "frozen_max_diff": 0.0},
            "flags": {"min_sharpness": None, "min_luma": 12.0, "max_saturated_pct": None},
        }
        self.config.write_text(json.dumps(self.config_data))
        rows = ([index_row(f"a_C1_f{i:05d}", "C1") for i in range(30)]
                + [index_row(f"b_C2_f{i:05d}", "C2") for i in range(10)]
                + [index_row(f"d_C1_f{i:05d}", "C1", status="discarded") for i in range(10)]
                + [index_row(f"t_C2_f{i:05d}", "C2", split="test") for i in range(30)])
        write_csv(self.index, INDEX_COLUMNS, rows)

    def run_main(self, *argv) -> int:
        self.stdout, self.stderr = StringIO(), StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return main(list(argv))

    def sample(self, *extra) -> int:
        return self.run_main("sample", "--index", str(self.index), "--out-dir",
                             str(self.out_dir), "--size", "8", *extra)

    def fit(self, *extra) -> int:
        return self.run_main("fit", "--sample", str(self.sample_csv), "--config",
                             str(self.config), *extra)

    # --- sample -------------------------------------------------------------

    def test_sample_writes_csv_only_from_train_and_val(self):
        self.assertEqual(self.sample(), 0)
        rows = read_csv(self.sample_csv)
        self.assertEqual(list(rows[0]), SAMPLE_COLUMNS)
        self.assertEqual(Counter(r["camera_id"] for r in rows), {"C1": 6, "C2": 2})
        self.assertFalse(any(r["frame_id"].startswith(("d_", "t_")) for r in rows))
        self.assertFalse((self.out_dir / "calibration_sample.html").exists())
        out = self.stdout.getvalue()
        self.assertIn("C1: 6", out)
        self.assertIn("train,val", out)

    def test_sample_custom_splits(self):
        self.assertEqual(self.sample("--splits", "test"), 0)
        rows = read_csv(self.sample_csv)
        self.assertTrue(all(r["split"] == "test" for r in rows))
        self.assertIn("splits test", self.stdout.getvalue())

    def test_sample_unknown_split_exit_2(self):
        self.assertEqual(self.sample("--splits", "train,holdout"), 2)
        self.assertIn("holdout", self.stderr.getvalue())
        self.assertFalse(self.sample_csv.exists())

    def test_overwriting_sample_removes_stale_html(self):
        self.sample()
        stale = self.out_dir / "calibration_sample.html"
        stale.write_text("old grid")
        self.assertEqual(self.sample(), 0)
        self.assertFalse(stale.exists())

    def test_first_sample_leaves_unrelated_html_alone(self):
        other = self.out_dir / "calibration_sample.html"
        other.parent.mkdir(parents=True)
        other.write_text("kept")
        self.assertEqual(self.sample(), 0)
        self.assertTrue(other.exists())

    def test_sample_is_deterministic(self):
        self.sample("--seed", "3")
        first = read_csv(self.sample_csv)
        self.sample("--seed", "3")
        self.assertEqual(read_csv(self.sample_csv), first)

    def test_refuses_to_overwrite_judged_sample(self):
        self.sample()
        rows = read_csv(self.sample_csv)
        rows[0]["judgment"] = "good"
        write_csv(self.sample_csv, SAMPLE_COLUMNS, rows)
        self.assertEqual(self.sample(), 2)
        self.assertIn("--overwrite", self.stderr.getvalue())
        self.assertEqual(read_csv(self.sample_csv)[0]["judgment"], "good")
        self.assertEqual(self.sample("--overwrite"), 0)
        self.assertEqual(read_csv(self.sample_csv)[0]["judgment"], "")

    def test_sample_missing_index_exit_2(self):
        self.index.unlink()
        self.assertEqual(self.sample(), 2)

    def test_sample_larger_than_kept_frames_exit_1(self):
        self.assertEqual(self.sample("--size", "41"), 1)

    # --- fit ----------------------------------------------------------------

    def write_judged(self, extra: list[dict] | None = None) -> None:
        rows = [judged("f1", "blurry", sharpness=10), judged("f2", "blurry", sharpness=20),
                judged("f3", "good", "C2", sharpness=300),
                judged("f4", "good", "C2", sharpness=400)]
        write_csv(self.sample_csv, SAMPLE_COLUMNS, rows + (extra or []))

    def test_fit_prints_without_writing(self):
        self.write_judged()
        before = self.config.read_text()
        self.assertEqual(self.fit(), 0)
        out = self.stdout.getvalue()
        self.assertIn("160", out)
        self.assertIn("dry run", out)
        self.assertEqual(self.config.read_text(), before)

    def test_fit_write_changes_only_flags(self):
        self.write_judged()
        self.assertEqual(self.fit("--write"), 0)
        data = json.loads(self.config.read_text())
        self.assertEqual(data["flags"],
                         {"min_sharpness": 160.0, "min_luma": None, "max_saturated_pct": None})
        for key in ("fps", "jpeg_quality", "saturation_value", "discard"):
            self.assertEqual(data[key], self.config_data[key])

    def test_fit_invalid_judgments_exit_1(self):
        self.write_judged([judged("bad1", ""), judged("bad2", "fuzzy")])
        before = self.config.read_text()
        self.assertEqual(self.fit("--write"), 1)
        err = self.stderr.getvalue()
        self.assertIn("bad1", err)
        self.assertIn("bad2", err)
        self.assertEqual(self.config.read_text(), before)

    def test_fit_missing_sample_exit_2(self):
        self.assertEqual(self.fit(), 2)

    def test_fit_missing_column_exit_2(self):
        write_csv(self.sample_csv, ["frame_id", "judgment"], [{"frame_id": "a", "judgment": "good"}])
        self.assertEqual(self.fit(), 2)


if __name__ == "__main__":
    unittest.main()
