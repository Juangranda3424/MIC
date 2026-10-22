"""CLI tests: argument handling, CSV output and --strict exit codes."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s00_register.cli import main
from ml.data_cleaning.s00_register.domain.video_record import COLUMNS

from .helpers import failing_probe, fake_probe, make_video


class MainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.root = self.base / "in"
        self.root.mkdir()
        self.addCleanup(self._tmp.cleanup)
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "CC BY NC 3.0")

    def run_main(self, out: Path, *extra: str, probe=fake_probe) -> int:
        return main(["--input", str(self.root), "--output", str(out), *extra], probe=probe)

    def test_refuses_output_inside_input(self):
        out = self.root / "manifest.csv"
        self.assertNotEqual(self.run_main(out), 0)
        self.assertFalse(out.exists())

    def test_writes_csv(self):
        out = self.base / "out" / "manifest.csv"
        self.assertEqual(self.run_main(out), 0)
        with out.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        self.assertEqual(list(rows[0].keys()), COLUMNS)

    def test_license_flag_written_and_blank_by_default(self):
        out = self.base / "m.csv"
        self.assertEqual(self.run_main(out, "--license", "CC BY-NC 3.0"), 0)
        with out.open(newline="") as fh:
            self.assertEqual(next(csv.DictReader(fh))["license_or_consent"], "CC BY-NC 3.0")
        self.assertEqual(self.run_main(out), 0)
        with out.open(newline="") as fh:
            row = next(csv.DictReader(fh))
        self.assertEqual((row["license_or_consent"], row["exclusion_reason"]), ("", "missing_license"))

    def test_strict_passes_without_label_json(self):
        out = self.base / "m.csv"
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"b")  # no label.json
        self.assertEqual(self.run_main(out, "--strict"), 0)

    def test_strict_fails_on_probe_failure_and_duplicate(self):
        out = self.base / "m.csv"
        self.assertNotEqual(self.run_main(out, "--strict", probe=failing_probe), 0)
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_2", b"a", "CC BY NC 3.0")
        self.assertNotEqual(self.run_main(out, "--strict"), 0)


if __name__ == "__main__":
    unittest.main()
