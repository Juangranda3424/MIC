"""CLI tests: real label files, output files, version overwrite guard and exit codes."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s05_import_labels.application.import_labels import (
    BOX_COLUMNS, FRAME_COLUMNS,
)
from ml.data_cleaning.s05_import_labels.cli import main

from .helpers import INDEX_COLUMNS, MANIFEST_COLUMNS, coco, index_row, manifest_row, read_csv, write_csv

GUN = "PAH1_C1_P1_V1_HB_1"
NEG = "N1_C1_P1_V1_HB_1"


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.raw = base / "raw"
        self.out = base / "labels"
        self.manifest = base / "manifest.csv"
        self.index = base / "frames_index.csv"
        label = self.raw / "Handgun" / GUN / "label.json"
        label.parent.mkdir(parents=True)
        label.write_text(json.dumps(coco({1: (640, 480), 2: (640, 480)}, [(2, [5, 5, 50, 40])])))
        write_csv(self.manifest, MANIFEST_COLUMNS,
                  [manifest_row(GUN), manifest_row(NEG, "No_Gun", "sin_objeto")])
        write_csv(self.index, INDEX_COLUMNS,
                  [index_row(GUN, 0), index_row(GUN, 1), index_row(NEG, 0, category="sin_objeto")])

    def run_cli(self, *extra: str) -> tuple[int, str, str]:
        argv = ["--input", str(self.raw), "--manifest", str(self.manifest), "--index",
                str(self.index), "--output-dir", str(self.out), *extra]
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_versioned_outputs(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        version = self.out / "v1"
        columns, frames = read_csv(version / "frames.csv")
        self.assertEqual(columns, FRAME_COLUMNS)
        self.assertEqual([r["label_state"] for r in frames], ["empty", "positive", "negative"])
        columns, boxes = read_csv(version / "boxes.csv")
        self.assertEqual(columns, BOX_COLUMNS)
        self.assertEqual(len(boxes), 1)
        meta = json.loads((version / "meta.json").read_text())
        self.assertEqual((meta["version"], meta["profile"]), ("v1", "uclm"))
        self.assertTrue(meta["created_at"].endswith("Z"))
        self.assertIn("positive 1", out)

    def test_custom_version_and_overwrite_guard(self):
        self.assertEqual(self.run_cli("--version", "v2")[0], 0)
        code, _, err = self.run_cli("--version", "v2")
        self.assertEqual(code, 2)
        self.assertIn("--overwrite", err)
        self.assertEqual(self.run_cli("--version", "v2", "--overwrite")[0], 0)

    def test_bad_version_name(self):
        for version in ("../x", "", "a/b"):
            with self.subTest(version=version):
                self.assertEqual(self.run_cli("--version", version)[0], 2)

    def test_output_inside_input_refused(self):
        self.out = self.raw / "labels"
        code, _, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("inside", err)
        self.assertFalse(self.out.exists())

    def test_errors_exit_one_but_outputs_written(self):
        write_csv(self.index, INDEX_COLUMNS, [index_row(GUN, 7)])
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("missing_in_labels", err)
        self.assertTrue((self.out / "v1" / "frames.csv").is_file())

    def test_invalid_inputs_exit_two(self):
        (self.raw / "Handgun" / GUN / "label.json").write_text("not json")
        self.assertEqual(self.run_cli()[0], 2)

    def test_missing_index_column_exit_two(self):
        write_csv(self.index, ["frame_id"], [{"frame_id": "x"}])
        self.assertEqual(self.run_cli()[0], 2)

    def test_profile_without_labels_exit_two(self):
        code, _, err = self.run_cli("--profile", "own_recordings")
        self.assertEqual(code, 2)
        self.assertIn("labels", err)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
