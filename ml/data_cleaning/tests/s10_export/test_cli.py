"""CLI tests: preconditions, validation exit codes, written files, --check-only."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s08_materialize.adapters.output_tree import MARKER
from ml.data_cleaning.s10_export.cli import main

from .helpers import Materialized, write_json

OWNED = ("data.yaml", "DATASET_CARD.md", "checksums.sha256", "export_meta.json")


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Materialized(Path(self._tmp.name))

    def run_cli(self, *extra: str) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        argv = ["--dataset", str(self.data.dir), "--card-config", str(self.data.card), *extra]
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_owned_files(self):
        code, out, err = self.run_cli("--manifest", str(self.data.manifest))
        self.assertEqual(code, 0, err)
        for name in OWNED:
            self.assertTrue((self.data.dir / name).is_file(), name)
        yaml = (self.data.dir / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("train: images/train\n", yaml)
        card = (self.data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")
        self.assertIn("CC BY-NC 3.0", card)
        self.assertIn("NOT ANONYMIZED", card)
        self.assertIn("C1: 4", card)
        self.assertIn("C2: 1", card)

    def test_checksums_cover_every_image_and_label(self):
        self.assertEqual(self.run_cli()[0], 0)
        lines = (self.data.dir / "checksums.sha256").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 12)
        self.assertEqual(lines, sorted(lines, key=lambda line: line.split("  ", 1)[1]))
        digest, rel = lines[0].split("  ", 1)
        self.assertEqual(rel, "images/test/G3_f0.jpg")
        self.assertEqual(digest, hashlib.sha256((self.data.dir / rel).read_bytes()).hexdigest())

    def test_checksums_pass_sha256sum(self):
        self.assertEqual(self.run_cli()[0], 0)
        try:
            result = subprocess.run(["sha256sum", "--quiet", "-c", "checksums.sha256"],
                                    cwd=self.data.dir, capture_output=True, text=True)
        except FileNotFoundError:
            self.skipTest("sha256sum not installed")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_export_meta(self):
        self.assertEqual(self.run_cli("--version", "v7")[0], 0)
        meta = json.loads((self.data.dir / "export_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], "v7")
        self.assertTrue(meta["created_at"].endswith("Z"))
        self.assertIn("git_commit", meta)
        self.assertEqual(meta["counts"]["val"]["label_states"]["empty"], 1)
        self.assertEqual(meta["counts"]["train"]["boxes"]["arma_de_fuego"], 1)
        self.assertEqual(meta["classes"], ["arma_de_fuego", "cuchillo", "objeto_no_peligroso"])
        self.assertFalse(meta["anonymized"])
        self.assertIn("s10_export_card", meta["configs"])
        self.assertEqual(len(meta["configs"]["s10_export_card"]["sha256"]), 64)
        self.assertIsNone(meta["quality"])
        self.assertEqual(meta["leakage_status"], "warn")

    def test_quality_and_labels_dirs(self):
        quality = write_json(Path(self._tmp.name) / "reports/metrics.json", {
            "gate_summary": {"total": 1, "passed": 0, "warnings": 1, "blocking_failed": 0},
            "gates": [{"id": "tiny_boxes", "severity": "warning", "status": "warn",
                       "detail": "53% tiny"}],
            "inputs": {}, "process": {}})
        labels = write_json(Path(self._tmp.name) / "labels/v1/meta.json",
                            {"version": "v1", "profile": "uclm"})
        code, _, err = self.run_cli("--quality-dir", str(quality.parent),
                                    "--labels-dir", str(labels.parent))
        self.assertEqual(code, 0, err)
        meta = json.loads((self.data.dir / "export_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["profile"], "uclm")
        self.assertEqual(meta["quality"]["gate_summary"]["warnings"], 1)
        card = (self.data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")
        self.assertIn("| tiny_boxes | warning | warn | 53% tiny |", card)

    def test_todo_warnings_and_not_anonymized_notice(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        self.assertIn("WARNING: card field 'authors' is a TODO placeholder", err)
        self.assertIn("WARNING: card field 'contact' is a TODO placeholder", err)
        self.assertIn("NOT ANONYMIZED", err)

    def test_check_only_writes_nothing(self):
        before = self.data.files()
        code, out, err = self.run_cli("--check-only")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.data.files(), before)
        self.assertIn("validation passed", out)

    def test_validation_failure_exits_1_and_writes_nothing(self):
        (self.data.dir / "labels/val/G2_f0.txt").write_text("5 0.5 0.5 0.1 0.1\n")
        (self.data.dir / "labels/test/N3_f0.txt").unlink()
        before = self.data.files()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("labels/val/G2_f0.txt: line 1", err)
        self.assertIn("images/test/N3_f0.jpg: no label file", err)
        self.assertEqual(self.data.files(), before)

    def test_unreadable_image_fails(self):
        (self.data.dir / "images/train/N1_f0.jpg").write_bytes(b"not an image")
        code, _, err = self.run_cli("--check-only")
        self.assertEqual(code, 1)
        self.assertIn("images/train/N1_f0.jpg: unreadable image", err)

    def test_no_marker_exits_1(self):
        (self.data.dir / MARKER).unlink()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn(MARKER, err)
        self.assertFalse((self.data.dir / "data.yaml").exists())

    def test_blocking_leakage_exits_1(self):
        report = json.loads((self.data.dir / "leakage_report.json").read_text())
        report["status"] = "fail"
        report["checks"][0]["status"] = "fail"
        write_json(self.data.dir / "leakage_report.json", report)
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("group:video_id", err)
        self.assertFalse((self.data.dir / "data.yaml").exists())

    def test_missing_leakage_report_exits_1(self):
        (self.data.dir / "leakage_report.json").unlink()
        self.assertEqual(self.run_cli()[0], 1)

    def test_invalid_card_config_exits_2(self):
        write_json(self.data.card, {"title": "x"})
        code, _, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("missing key", err)

    def test_missing_dataset_dir_exits_2(self):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--dataset", str(Path(self._tmp.name) / "nope"),
                         "--card-config", str(self.data.card)])
        self.assertEqual(code, 2)

    def test_rerun_overwrites_owned_files(self):
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.run_cli("--version", "v2")[0], 0)
        card = (self.data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")
        self.assertIn("(v2)", card)
        checksums = (self.data.dir / "checksums.sha256").read_text(encoding="utf-8")
        self.assertNotIn("data.yaml", checksums)


if __name__ == "__main__":
    unittest.main()
