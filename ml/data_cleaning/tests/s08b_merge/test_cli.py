"""CLI tests: merged tree, dataset column, hard links, preconditions, collisions and leakage."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s08_materialize.adapters.output_tree import MARKER
from ml.data_cleaning.s08b_merge.cli import main
from ml.data_cleaning.s10_export.cli import main as export_main

from .helpers import INDEX_COLUMNS, make_source, read_index, snapshot, write_index

MERGED_CARD = (Path(__file__).resolve().parents[2] / "s10_export/config/merged_card.json")


class MergeCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.a = make_source(self.root, "alpha", seed=1)
        self.b = make_source(self.root, "beta", seed=100)
        self.out = self.root / "processed" / "merged"

    def run_cli(self, *sources: str, extra: tuple[str, ...] = ()) -> tuple[int, str, str]:
        sources = sources or (f"a={self.a}", f"b={self.b}")
        argv = [arg for spec in sources for arg in ("--source", spec)]
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([*argv, "--output", str(self.out), *extra])
        return code, out.getvalue(), err.getvalue()

    def report(self) -> dict:
        return json.loads((self.out / "leakage_report.json").read_text(encoding="utf-8"))

    def assert_nothing_written(self):
        self.assertFalse(self.out.exists() and any(self.out.iterdir()))

    def test_merges_splits_with_dataset_column_and_hard_links(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        for split in ("train", "val", "test"):
            self.assertEqual(len(list((self.out / "images" / split).iterdir())), 4)
            self.assertEqual(len(list((self.out / "labels" / split).iterdir())), 4)
        rows = read_index(self.out / "materialized_index.csv")
        self.assertEqual(list(rows[0]), ["dataset", *INDEX_COLUMNS])
        self.assertEqual(sorted({r["dataset"] for r in rows}), ["a", "b"])
        self.assertEqual(sum(r["dataset"] == "b" for r in rows), 6)
        for rel in ("images/val/beta_val_f00000.jpg", "labels/val/beta_val_f00000.txt"):
            self.assertEqual(os.stat(self.out / rel).st_ino, os.stat(self.b / rel).st_ino)
        self.assertTrue((self.out / MARKER).is_file())
        report = self.report()
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["link"], {"requested": "hardlink", "hardlink": 12, "copy": 0})
        self.assertEqual(report["datasets"]["b"]["frames"], 6)
        self.assertEqual(report["counts"]["train"]["images"], 4)
        self.assertIn("leakage status: pass", out)

    def test_s10_export_runs_on_the_merged_output(self):
        self.assertEqual(self.run_cli()[0], 0)
        err = StringIO()
        with redirect_stdout(StringIO()), redirect_stderr(err):
            code = export_main(["--dataset", str(self.out), "--card-config", str(MERGED_CARD)])
        self.assertEqual(code, 0, err.getvalue())
        self.assertTrue((self.out / "data.yaml").is_file())
        self.assertTrue((self.out / "checksums.sha256").is_file())

    def test_train_only_input_merges_into_a_cctv_dataset_and_exports(self):
        train_only = make_source(self.root, "sohas", seed=200, splits=("train",))
        code, out, err = self.run_cli(f"a={self.a}", f"sohas={train_only}")
        self.assertEqual(code, 0, err)
        counts = self.report()["counts"]
        self.assertEqual({s: counts[s]["images"] for s in counts},
                         {"train": 4, "val": 2, "test": 2})
        self.assertEqual(self.report()["datasets"]["sohas"]["counts"]["val"]["images"], 0)
        self.assertEqual(self.report()["status"], "pass")
        err = StringIO()
        with redirect_stdout(StringIO()), redirect_stderr(err):
            code = export_main(["--dataset", str(self.out), "--card-config", str(MERGED_CARD)])
        self.assertEqual(code, 0, err.getvalue())

    def test_train_only_inputs_alone_still_fail_class_coverage(self):
        one = make_source(self.root, "sohas", seed=200, splits=("train",))
        two = make_source(self.root, "sohas2", seed=300, splits=("train",))
        code, out, err = self.run_cli(f"a={one}", f"b={two}")
        self.assertEqual(code, 1)
        self.assertIn("class_coverage", err)
        self.assert_nothing_written()

    def test_config_cannot_waive_class_coverage_on_the_union(self):
        one = make_source(self.root, "sohas", seed=200, splits=("train",))
        two = make_source(self.root, "sohas2", seed=300, splits=("train",))
        config = self.root / "relaxed.json"
        config.write_text(json.dumps({"require_class_coverage": False}))
        code, _, err = self.run_cli(f"a={one}", f"b={two}", extra=("--config", str(config)))
        self.assertEqual(code, 1)
        self.assertIn("class_coverage", err)
        self.assert_nothing_written()

    def test_inputs_are_untouched(self):
        before = {name: snapshot(path) for name, path in (("a", self.a), ("b", self.b))}
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual({"a": snapshot(self.a), "b": snapshot(self.b)}, before)

    def test_input_warning_is_carried_into_the_status(self):
        warned = make_source(self.root, "gamma", seed=200, status="warn")
        code, _, err = self.run_cli(f"a={self.a}", f"g={warned}")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.report()["status"], "warn")
        self.assertEqual(self.report()["datasets"]["g"]["status"], "warn")

    def test_frame_id_collision_fails(self):
        twin = make_source(self.root / "other", "alpha", seed=300)
        code, _, err = self.run_cli(f"a={self.a}", f"t={twin}")
        self.assertEqual(code, 1)
        self.assertIn("frame_id", err)
        self.assert_nothing_written()

    def test_output_file_name_collision_fails(self):
        rows = read_index(self.b / "materialized_index.csv")
        rows[0]["image_rel_path"] = "images/train/alpha_train_f00000.jpg"
        write_index(self.b, rows)
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("images/train/alpha_train_f00000.jpg", err)
        self.assert_nothing_written()

    def test_missing_marker_fails(self):
        (self.b / MARKER).unlink()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn(MARKER, err)
        self.assert_nothing_written()

    def test_failed_input_leakage_fails(self):
        failed = make_source(self.root, "delta", seed=400, status="fail")
        code, _, err = self.run_cli(f"a={self.a}", f"d={failed}")
        self.assertEqual(code, 1)
        self.assertIn("blocking", err)
        self.assert_nothing_written()

    def test_class_mismatch_fails(self):
        odd = make_source(self.root, "epsilon", seed=500,
                          classes=("arma_de_fuego", "objeto_no_peligroso", "cuchillo"))
        code, _, err = self.run_cli(f"a={self.a}", f"e={odd}")
        self.assertEqual(code, 1)
        self.assertIn("classes", err)
        self.assert_nothing_written()

    def test_data_yaml_names_must_match_the_report_classes(self):
        text = (self.b / "data.yaml").read_text(encoding="utf-8")
        (self.b / "data.yaml").write_text(text.replace("1: cuchillo", "1: knife"),
                                          encoding="utf-8")
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("data.yaml", err)

    def test_combined_leakage_failure_fails(self):
        # The same image bytes in alpha/train and beta/test: identical file across splits.
        shutil.copyfile(self.a / "images/train/alpha_train_f00000.jpg",
                        self.b / "images/test/beta_test_f00000.jpg")
        rows = read_index(self.b / "materialized_index.csv")
        source = read_index(self.a / "materialized_index.csv")[0]
        target = next(r for r in rows if r["frame_id"] == "beta_test_f00000")
        target.update(sha256=source["sha256"], phash=source["phash"])
        write_index(self.b, rows)
        code, out, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("identical_files", err)
        self.assert_nothing_written()

    def test_missing_input_file_fails(self):
        (self.b / "labels/val/beta_val_f00001.txt").unlink()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("labels/val/beta_val_f00001.txt", err)
        self.assert_nothing_written()

    def test_check_only_writes_nothing(self):
        code, out, err = self.run_cli(extra=("--check-only",))
        self.assertEqual(code, 0, err)
        self.assertFalse(self.out.exists())

    def test_refuses_non_empty_output_without_marker(self):
        self.out.mkdir(parents=True)
        (self.out / "keep.txt").write_text("x", encoding="utf-8")
        self.assertEqual(self.run_cli(extra=("--overwrite",))[0], 2)
        self.assertTrue((self.out / "keep.txt").is_file())

    def test_overwrite_replaces_own_output(self):
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.run_cli()[0], 2)
        code, _, err = self.run_cli(extra=("--overwrite",))
        self.assertEqual(code, 0, err)
        self.assertEqual(len(read_index(self.out / "materialized_index.csv")), 12)

    def test_output_inside_an_input_is_refused(self):
        self.out = self.a / "merged"
        self.assertEqual(self.run_cli()[0], 2)

    def test_invalid_source_specs(self):
        for specs in ((f"a={self.a}",), (f"a={self.a}", f"a={self.b}"), (f"{self.a}", f"b={self.b}"),
                      (f"a={self.a}", f"b={self.a}"), (f"a b={self.a}", f"b={self.b}")):
            with self.subTest(specs=specs):
                self.assertEqual(self.run_cli(*specs)[0], 2)


if __name__ == "__main__":
    unittest.main()
