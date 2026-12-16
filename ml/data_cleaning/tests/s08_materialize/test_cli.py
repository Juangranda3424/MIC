"""CLI tests: tree layout, index, report, exit codes, --check-only and overwrite safety."""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from PIL import Image

from ml.data_cleaning.s08_materialize.adapters.output_tree import MARKER
from ml.data_cleaning.s08_materialize.cli import main

from .helpers import Dataset

INDEX_HEADER = ["frame_id", "video_id", "split", "label_state", "box_count",
                "n_arma_de_fuego", "n_cuchillo", "n_objeto_no_peligroso", "image_rel_path",
                "label_rel_path", "sha256", "phash"]


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Dataset(Path(self._tmp.name))
        self.out = Path(self._tmp.name) / "processed" / "ds"

    def run_cli(self, *extra: str, redundancy: bool = True) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(self.data.argv(self.out, *extra, redundancy=redundancy))
        return code, out.getvalue(), err.getvalue()

    def report(self) -> dict:
        return json.loads((self.out / "leakage_report.json").read_text(encoding="utf-8"))

    def test_materializes_ultralytics_layout(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        for split in ("train", "val", "test"):
            self.assertEqual(len(list((self.out / "images" / split).iterdir())), 4)
            self.assertEqual(len(list((self.out / "labels" / split).iterdir())), 4)
        self.assertEqual((self.out / "labels/train/G_train_f00000.txt").read_text(),
                         "0 0.375000 0.500000 0.500000 0.500000\n")
        self.assertEqual((self.out / "labels/val/N_val_f00001.txt").read_text(), "")
        image = self.out / "images/test/G_test_f00000.jpg"
        self.assertTrue(os.path.samefile(
            image, self.data.frames_dir / "G_test/G_test_f00000.jpg"))
        self.assertTrue((self.out / MARKER).is_file())
        self.assertIn("near_duplicates", out)

    def test_index_and_report(self):
        self.assertEqual(self.run_cli()[0], 0)
        with (self.out / "materialized_index.csv").open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        self.assertEqual(reader.fieldnames, INDEX_HEADER)
        self.assertEqual(len(rows), 12)
        row = next(r for r in rows if r["frame_id"] == "G_val_f00001")
        self.assertEqual((row["split"], row["label_state"], row["n_arma_de_fuego"]),
                         ("val", "positive", "1"))
        self.assertEqual(row["image_rel_path"], "images/val/G_val_f00001.jpg")
        self.assertEqual(row["label_rel_path"], "labels/val/G_val_f00001.txt")
        self.assertEqual(len(row["sha256"]), 64)
        report = self.report()
        self.assertEqual(report["status"], "warn")
        self.assertEqual(report["link"], {"requested": "hardlink", "hardlink": 12, "copy": 0})
        self.assertEqual(report["counts"]["test"]["images"], 4)
        checks = {c["id"]: c["status"] for c in report["checks"]}
        self.assertEqual(checks["group:subject_id"], "warn")
        self.assertEqual(checks["group:location_id"], "pass")
        self.assertEqual(checks["class_coverage"], "pass")

    def test_link_copy_and_redundancy_selection(self):
        self.data.redundancy_rows[0]["selected"] = "false"
        self.data.write()
        code, _, err = self.run_cli("--link", "copy")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.report()["link"], {"requested": "copy", "hardlink": 0, "copy": 11})
        self.assertFalse((self.out / "images/train/G_train_f00000.jpg").exists())
        self.assertFalse(os.path.samefile(self.out / "images/train/G_train_f00001.jpg",
                                          self.data.frames_dir / "G_train/G_train_f00001.jpg"))

    def test_overwrite_safety(self):
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.run_cli()[0], 2)
        self.assertEqual(self.run_cli("--overwrite")[0], 0)
        (self.out / MARKER).unlink()
        code, _, err = self.run_cli("--overwrite")
        self.assertEqual(code, 2)
        self.assertIn(MARKER, err)

    def test_output_inside_frames_dir_is_refused(self):
        self.out = self.data.frames_dir / "ds"
        self.assertEqual(self.run_cli()[0], 2)
        self.assertFalse(self.out.exists())

    def test_check_only_writes_nothing_but_the_optional_report(self):
        code, out, _ = self.run_cli("--check-only")
        self.assertEqual(code, 0)
        self.assertFalse(self.out.exists())
        self.assertIn("class_coverage", out)
        report = Path(self._tmp.name) / "check.json"
        self.assertEqual(self.run_cli("--check-only", "--report", str(report))[0], 0)
        self.assertEqual(json.loads(report.read_text())["mode"], "check-only")

    def test_identical_file_across_splits_blocks(self):
        shutil.copyfile(self.data.frames_dir / "N_train/N_train_f00000.jpg",
                        self.data.frames_dir / "N_test/N_test_f00000.jpg")
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("identical_files", err)
        self.assertFalse(self.out.exists())
        report = Path(self._tmp.name) / "check.json"
        self.assertEqual(self.run_cli("--check-only", "--report", str(report))[0], 1)
        collisions = next(c for c in json.loads(report.read_text())["checks"]
                          if c["id"] == "identical_files")["details"]["collisions"]
        self.assertEqual(len(collisions), 1)

    def test_near_duplicate_across_splits_warns_only(self):
        src = self.data.frames_dir / "N_train/N_train_f00000.jpg"
        with Image.open(src) as image:
            image.save(self.data.frames_dir / "N_val/N_val_f00000.jpg", quality=80)
        code, _, err = self.run_cli()
        self.assertEqual(code, 0, err)
        check = next(c for c in self.report()["checks"] if c["id"] == "near_duplicates")
        self.assertEqual(check["status"], "warn")
        self.assertEqual(check["details"]["pairs"]["train/val"], 1)

    def test_unlabeled_frame_blocks_and_is_listed(self):
        row = next(r for r in self.data.label_rows if r["frame_id"] == "N_val_f00001")
        row["label_state"] = "unlabeled"
        self.data.write()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("N_val_f00001", err)
        self.assertIn("unlabeled", err)
        self.assertFalse(self.out.exists())

    def test_class_missing_from_a_split_blocks(self):
        for row in self.data.label_rows:
            if row["video_id"] == "G_test":
                row["label_state"], row["box_count"] = "empty", "0"
        self.data.box_rows = [b for b in self.data.box_rows if b["video_id"] != "G_test"]
        self.data.write()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("class_coverage", err)

    def keep_train_only(self):
        keep = {"train"}
        self.data.index_rows = [r for r in self.data.index_rows if r["split"] in keep]
        self.data.assignment_rows = [r for r in self.data.assignment_rows if r["split"] in keep]
        self.data.label_rows = [r for r in self.data.label_rows if r["split"] in keep]
        self.data.box_rows = [r for r in self.data.box_rows if r["split"] in keep]
        self.data.redundancy_rows = [r for r in self.data.redundancy_rows if r["split"] in keep]
        self.data.write()

    def test_train_only_dataset_blocks_by_default_and_passes_when_not_required(self):
        self.keep_train_only()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("class_coverage", err)
        config = Path(self._tmp.name) / "train_only.json"
        config.write_text(json.dumps({"require_class_coverage": False}))
        code, out, err = self.run_cli("--config", str(config))
        self.assertEqual(code, 0, err)
        self.assertEqual(len(list((self.out / "images" / "train").iterdir())), 4)
        for split in ("val", "test"):
            self.assertEqual(list((self.out / "images" / split).glob("*")), [])
        report = self.report()
        self.assertEqual(report["status"], "pass")
        by_id = {c["id"]: c["status"] for c in report["checks"]}
        self.assertEqual(by_id["class_coverage"], "pass")
        self.assertIs(report["config"]["require_class_coverage"], False)
        self.assertEqual(report["counts"]["val"]["images"], 0)

    def test_report_config_is_unchanged_for_a_default_run(self):
        self.assertEqual(self.run_cli()[0], 0)
        self.assertNotIn("require_class_coverage", self.report()["config"])

    def test_unreadable_inputs_and_bad_config_exit_2(self):
        self.data.index.unlink()
        self.assertEqual(self.run_cli()[0], 2)
        self.data.write()
        config = Path(self._tmp.name) / "bad.json"
        config.write_text(json.dumps({"near_duplicate_max_hamming": 99}))
        self.assertEqual(self.run_cli("--config", str(config))[0], 2)
        shutil.rmtree(self.data.frames_dir / "G_val")
        self.assertEqual(self.run_cli()[0], 2)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
